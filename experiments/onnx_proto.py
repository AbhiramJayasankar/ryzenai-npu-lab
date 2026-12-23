"""Read an ONNX model's graph and weights with the standard library and NumPy only.

The NumPy TDT decoder (experiment 016) needs the initializers of
decoder_joint-model.onnx. The `onnx` package is not in the app's runtime, so this
module decodes the few protobuf messages it needs by hand: ModelProto.graph,
GraphProto.node/initializer/input/output, NodeProto, AttributeProto and
TensorProto. Only tensors stored inside the file are supported (no external
data), which is the case for the decoder.

Field numbers follow onnx/onnx.proto (IR version 3 and later).
"""

import struct

import numpy as np

# TensorProto.DataType -> NumPy dtype
_DTYPES = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64,
           9: np.bool_, 10: np.float16, 11: np.float64, 12: np.uint32, 13: np.uint64}


def _varint(buf, pos):
    shift = result = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Yield (field number, wire type, value) for one protobuf message."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            n, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + n], pos + n
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, wire, val


def _signed(v):
    return v - (1 << 64) if v >= 1 << 63 else v


def _ints(wire, val):
    """Repeated int64: packed (wire 2) or one value (wire 0)."""
    if wire == 0:
        return [_signed(val)]
    out, pos = [], 0
    while pos < len(val):
        v, pos = _varint(val, pos)
        out.append(_signed(v))
    return out


def tensor(buf):
    """TensorProto -> (name, ndarray)."""
    dims, dtype, name, raw = [], 1, "", None
    floats, int32s, int64s, doubles = [], [], [], []
    for num, wire, val in _fields(buf):
        if num == 1:
            dims += _ints(wire, val)
        elif num == 2:
            dtype = val
        elif num == 4:
            floats.append(np.frombuffer(bytes(val), "<f4") if wire == 2 else np.frombuffer(bytes(val), "<f4"))
        elif num == 5:
            int32s += _ints(wire, val)
        elif num == 7:
            int64s += _ints(wire, val)
        elif num == 8:
            name = bytes(val).decode()
        elif num == 9:
            raw = bytes(val)
        elif num == 10:
            doubles.append(np.frombuffer(bytes(val), "<f8"))
        elif num in (13, 14) and (num == 13 or val == 1):
            raise ValueError(f"tensor {name or '?'} uses external data, which is not supported")
    np_dtype = _DTYPES.get(dtype)
    if np_dtype is None:
        raise ValueError(f"tensor {name}: unsupported data type {dtype}")
    if raw is not None:
        arr = np.frombuffer(raw, np.dtype(np_dtype).newbyteorder("<")).astype(np_dtype)
    elif floats:
        arr = np.concatenate(floats).astype(np_dtype)
    elif doubles:
        arr = np.concatenate(doubles).astype(np_dtype)
    elif int64s:
        arr = np.array(int64s, dtype=np_dtype)
    else:  # int32_data also holds int8/int16/uint8/bool/float16 bit patterns
        arr = np.array(int32s, dtype=np.int64)
        arr = arr.astype(np.uint16).view(np.float16) if np_dtype == np.float16 else arr.astype(np_dtype)
    return name, arr.reshape(dims).copy()


def attribute(buf):
    name, out = "", {}
    for num, wire, val in _fields(buf):
        if num == 1:
            name = bytes(val).decode()
        elif num == 2:
            out["f"] = struct.unpack("<f", bytes(val))[0]
        elif num == 3:
            out["i"] = _signed(val)
        elif num == 4:
            out["s"] = bytes(val).decode(errors="replace")
        elif num == 5:
            out["t"] = tensor(val)[1]
        elif num == 6:
            out["g"] = graph(val)
        elif num == 7:
            out.setdefault("floats", []).extend(np.frombuffer(bytes(val), "<f4").tolist() if wire == 2
                                                else struct.unpack("<f", bytes(val)))
        elif num == 8:
            out.setdefault("ints", []).extend(_ints(wire, val))
        elif num == 9:
            out.setdefault("strings", []).append(bytes(val).decode(errors="replace"))
    value = next((out[k] for k in ("t", "g", "floats", "ints", "strings", "s", "f", "i") if k in out), None)
    return name, value


def node(buf):
    n = {"inputs": [], "outputs": [], "name": "", "op": "", "domain": "", "attrs": {}}
    for num, _, val in _fields(buf):
        if num == 1:
            n["inputs"].append(bytes(val).decode())
        elif num == 2:
            n["outputs"].append(bytes(val).decode())
        elif num == 3:
            n["name"] = bytes(val).decode()
        elif num == 4:
            n["op"] = bytes(val).decode()
        elif num == 5:
            k, v = attribute(val)
            n["attrs"][k] = v
        elif num == 7:
            n["domain"] = bytes(val).decode()
    return n


def _value_name(buf):
    for num, _, val in _fields(buf):
        if num == 1:
            return bytes(val).decode()
    return ""


def graph(buf):
    g = {"nodes": [], "initializers": {}, "inputs": [], "outputs": []}
    for num, _, val in _fields(buf):
        if num == 1:
            g["nodes"].append(node(val))
        elif num == 5:
            k, v = tensor(val)
            g["initializers"][k] = v
        elif num == 11:
            g["inputs"].append(_value_name(val))
        elif num == 12:
            g["outputs"].append(_value_name(val))
    return g


def load(path):
    """Graph of an ONNX file: {"nodes", "initializers", "inputs", "outputs", "opsets"}."""
    with open(path, "rb") as f:
        buf = memoryview(f.read())
    g, opsets = None, {}
    for num, _, val in _fields(buf):
        if num == 7:
            g = graph(val)
        elif num == 8:  # OperatorSetIdProto: 1 domain, 2 version
            dom, ver = "", 0
            for n2, _, v2 in _fields(val):
                if n2 == 1:
                    dom = bytes(v2).decode()
                elif n2 == 2:
                    ver = v2
            opsets[dom] = ver
    if g is None:
        raise ValueError(f"{path}: no graph")
    g["opsets"] = opsets
    return g

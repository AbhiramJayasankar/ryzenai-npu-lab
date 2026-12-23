"""NumPy TDT decoder (experiment 016) on tiny random weights; no model download.

* The NumPy step matches a straightforward reference written from the ONNX
  operator definitions (LSTM gate order i, o, f, c; both biases; the joint
  recomputed in full for every step).
* The greedy loop in Parakeet.decode_tokens is the loop that decode() had
  before experiment 016 (kept verbatim below as `legacy_decode`), including
  the MAX_TOKENS_PER_STEP cap.
* onnx_proto reads a hand-written model with the same graph as
  decoder_joint-model.onnx, check_graph accepts it and rejects changed graphs,
  and, where onnxruntime is installed, ONNX Runtime and NumPy agree on it.
"""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import onnx_proto  # noqa: E402
import parakeet_pipeline as pp  # noqa: E402
import tdt_numpy as tn  # noqa: E402

V, E, H, D, J, NDUR, LAYERS = 7, 4, 5, 6, 8, 3, 2  # 6 tokens + blank, durations 0..2
BLANK = V - 1


def random_weights(seed, scale=0.6):
    rng = np.random.default_rng(seed)

    def r(*shape):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    lstm = [(r(4 * H, E if k == 0 else H), r(4 * H, H), r(8 * H)) for k in range(LAYERS)]
    return dict(embed=r(V, E), lstm=lstm, w_enc=r(D, J), b_enc=r(J), w_pred=r(H, J), b_pred=r(J),
                w_out=r(J, V + NDUR), b_out=r(V + NDUR))


# -- reference: the ONNX graph, operator by operator --------------------------------

def sig(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def reference_step(w, frame, last, h, c):
    """One decoder_joint call. h, c: [layers, H]. Returns (logits, h', c'), float64."""
    x = w["embed"][last].astype(np.float64)
    h_out, c_out = np.zeros_like(h, np.float64), np.zeros_like(c, np.float64)
    for k, (W, R, B) in enumerate(w["lstm"]):
        Wi, Wo, Wf, Wc = np.split(W.astype(np.float64), 4)
        Ri, Ro, Rf, Rc = np.split(R.astype(np.float64), 4)
        Wb, Rb = np.split(B.astype(np.float64), 2)
        Wbi, Wbo, Wbf, Wbc = np.split(Wb, 4)
        Rbi, Rbo, Rbf, Rbc = np.split(Rb, 4)
        hp, cp = h[k].astype(np.float64), c[k].astype(np.float64)
        i = sig(Wi @ x + Rbi + Ri @ hp + Wbi)
        f = sig(Wf @ x + Rbf + Rf @ hp + Wbf)
        g = np.tanh(Wc @ x + Rbc + Rc @ hp + Wbc)
        o = sig(Wo @ x + Rbo + Ro @ hp + Wbo)
        c_out[k] = f * cp + i * g
        h_out[k] = o * np.tanh(c_out[k])
        x = h_out[k]
    enc = frame.astype(np.float64) @ w["w_enc"] + w["b_enc"]
    pred = x @ w["w_pred"] + w["b_pred"]
    z = np.maximum(enc + pred, 0)
    return z @ w["w_out"] + w["b_out"], h_out, c_out


class FakeSession:
    """Stands in for the decoder_joint ONNX session, computing reference_step."""

    def __init__(self, w):
        self.w = w

    def get_inputs(self):
        class X:
            def __init__(self, name, shape):
                self.name, self.shape = name, shape
        return [X("input_states_1", [LAYERS, "b", H]), X("input_states_2", [LAYERS, "b", H])]

    def run(self, names, feeds):
        frame = feeds["encoder_outputs"][0, :, 0]
        last = int(feeds["targets"][0, 0])
        out, h, c = reference_step(self.w, frame, last, feeds["input_states_1"][:, 0], feeds["input_states_2"][:, 0])
        return [out.astype(np.float32)[None, None, None], h[:, None].astype(np.float32),
                c[:, None].astype(np.float32)]


def legacy_decode(dec, blank, vocab_size, enc, enc_len, state_shape):
    """Parakeet.decode() as it was before experiment 016, returning tokens."""
    frames = enc[0].T
    state = (np.zeros(state_shape, np.float32), np.zeros(state_shape, np.float32))
    tokens, t, emitted = [], 0, 0
    n = int(enc_len[0])
    while t < n:
        out, s1, s2 = dec.run(["outputs", "output_states_1", "output_states_2"], {
            "encoder_outputs": frames[t][None, :, None],
            "targets": np.array([[tokens[-1] if tokens else blank]], dtype=np.int32),
            "target_length": np.array([1], dtype=np.int32),
            "input_states_1": state[0], "input_states_2": state[1]})
        out = np.squeeze(out)
        token = int(out[:vocab_size].argmax())
        step = int(out[vocab_size:].argmax())
        if token != blank:
            state = (s1, s2)
            tokens.append(token)
            emitted += 1
        if step > 0:
            t += step
            emitted = 0
        elif token == blank or emitted == pp.MAX_TOKENS_PER_STEP:
            t += 1
            emitted = 0
    return tokens


def model():
    m = pp.Parakeet.__new__(pp.Parakeet)  # only the decoding loop is used: no ONNX files
    m.blank, m.vocab_size = BLANK, V
    return m


@pytest.mark.parametrize("seed", range(5))
def test_numpy_step_matches_reference(seed):
    w = random_weights(seed)
    dec = tn.NumpyTdt(**w)
    rng = np.random.default_rng(100 + seed)
    frames = rng.standard_normal((12, D)).astype(np.float32)
    dec.begin(frames, BLANK)
    h = np.zeros((LAYERS, H))
    c = np.zeros((LAYERS, H))
    last = BLANK
    for t in range(12):
        out = dec.step(t)
        ref, h2, c2 = reference_step(w, frames[t], last, h, c)
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
        if rng.random() < 0.6:  # emit a random token: the state moves on
            token = int(rng.integers(0, BLANK))
            dec.commit(token)
            h, c, last = h2, c2, token
            s1, s2 = dec.state
            np.testing.assert_allclose(s1[:, 0], h, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(s2[:, 0], c, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_greedy_loop_unchanged_and_numpy_identical(seed):
    w = random_weights(seed, scale=0.6 + 0.1 * (seed % 5))
    rng = np.random.default_rng(seed)
    T = int(rng.integers(1, 40))
    enc = (rng.standard_normal((1, D, T + 3)) * 2).astype(np.float32)  # 3 padding frames past enc_len
    enc_len = np.array([T])
    m = model()
    legacy = legacy_decode(FakeSession(w), BLANK, V, enc, enc_len, (LAYERS, 1, H))
    assert m.decode_tokens(enc, enc_len, pp.OnnxTdt(FakeSession(w))) == legacy
    assert m.decode_tokens(enc, enc_len, tn.NumpyTdt(**w)) == legacy


def test_max_tokens_per_step_cap():
    w = random_weights(0)
    w["b_out"] = w["b_out"].copy()
    w["b_out"][2] += 100.0  # always emit token 2 ...
    w["b_out"][V] += 100.0  # ... with duration 0, so only the cap moves t on
    m = model()
    enc = np.zeros((1, D, 3), np.float32)
    tokens = m.decode_tokens(enc, np.array([3]), tn.NumpyTdt(**w))
    assert tokens == [2] * (3 * pp.MAX_TOKENS_PER_STEP)
    assert tokens == legacy_decode(FakeSession(w), BLANK, V, enc, np.array([3]), (LAYERS, 1, H))


def test_empty_piece():
    m = model()
    assert m.decode_tokens(np.zeros((1, D, 4), np.float32), np.array([0]), tn.NumpyTdt(**random_weights(1))) == []


# -- a hand-written ONNX file with the decoder_joint graph ------------------------------

def _key(num, wire):
    return _varint(num << 3 | wire)


def _varint(v):
    v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _bytes(num, data):
    data = data.encode() if isinstance(data, str) else bytes(data)
    return _key(num, 2) + _varint(len(data)) + data


def _int(num, v):
    return _key(num, 0) + _varint(v)


def _tensor(name, arr):
    arr = np.asarray(arr)
    dtype = {np.float32: 1, np.int64: 7}[arr.dtype.type]
    dims = b"".join(_int(1, d) for d in arr.shape)
    return dims + _int(2, dtype) + _bytes(8, name) + _bytes(9, arr.astype(arr.dtype.newbyteorder("<")).tobytes())


def _attr(name, value):
    if isinstance(value, np.ndarray):
        return _bytes(1, name) + _bytes(5, _tensor("", value)) + _int(20, 4)
    if isinstance(value, list):
        return _bytes(1, name) + b"".join(_int(8, v) for v in value) + _int(20, 7)
    if isinstance(value, float):
        return _bytes(1, name) + _key(2, 5) + struct.pack("<f", value) + _int(20, 1)
    if isinstance(value, str):
        return _bytes(1, name) + _bytes(4, value) + _int(20, 3)
    return _bytes(1, name) + _int(3, value) + _int(20, 2)


def _node(op, inputs, outputs, **attrs):
    return (b"".join(_bytes(1, i) for i in inputs) + b"".join(_bytes(2, o) for o in outputs)
            + _bytes(4, op) + b"".join(_bytes(5, _attr(k, v)) for k, v in attrs.items()))


def _value_info(name, elem, dims):
    shape = b"".join(_bytes(1, _int(1, d) if isinstance(d, int) else _bytes(2, d)) for d in dims)
    return _bytes(1, name) + _bytes(2, _bytes(1, _int(1, elem) + _bytes(2, shape)))


def write_decoder(path, w, lstm_attrs=None, activation="Relu"):
    """decoder_joint graph as exported for onnx-asr (same node list, small sizes)."""
    nodes, k = [], [0]

    def const(*vals):
        name = f"/const{k[0]}"
        k[0] += 1
        nodes.append(_node("Constant", [], [name], value=np.array(vals, np.int64)))
        return name

    nodes.append(_node("Cast", ["targets"], ["/cast"], to=7))
    nodes.append(_node("Gather", ["embed", "/cast"], ["/emb"]))
    nodes.append(_node("Transpose", ["/emb"], ["/x0"], perm=[1, 0, 2]))
    x = "/x0"
    for i in range(LAYERS):
        hs, cs = f"/h0_{i}", f"/c0_{i}"
        nodes.append(_node("Slice", ["input_states_1", const(i), const(i + 1), const(0)], [hs]))
        nodes.append(_node("Slice", ["input_states_2", const(i), const(i + 1), const(0)], [cs]))
        nodes.append(_node("LSTM", [x, f"W{i}", f"R{i}", f"B{i}", "", hs, cs], [f"/y{i}", f"/h{i}", f"/c{i}"],
                           hidden_size=H, **(lstm_attrs or {})))
        nodes.append(_node("Squeeze", [f"/y{i}", const(1)], [f"/x{i + 1}"]))
        x = f"/x{i + 1}"
    nodes.append(_node("Concat", [f"/h{i}" for i in range(LAYERS)], ["output_states_1"], axis=0))
    nodes.append(_node("Concat", [f"/c{i}" for i in range(LAYERS)], ["output_states_2"], axis=0))
    nodes.append(_node("Transpose", ["encoder_outputs"], ["/encT"], perm=[0, 2, 1]))
    nodes.append(_node("Transpose", [x], ["/predT"], perm=[1, 0, 2]))
    nodes.append(_node("MatMul", ["/encT", "w_enc"], ["/encmm"]))
    nodes.append(_node("Add", ["b_enc", "/encmm"], ["/enc"]))
    nodes.append(_node("MatMul", ["/predT", "w_pred"], ["/predmm"]))
    nodes.append(_node("Add", ["b_pred", "/predmm"], ["/pred"]))
    nodes.append(_node("Unsqueeze", ["/enc", const(2)], ["/encU"]))
    nodes.append(_node("Unsqueeze", ["/pred", const(1)], ["/predU"]))
    nodes.append(_node("Add", ["/encU", "/predU"], ["/sum"]))
    nodes.append(_node(activation, ["/sum"], ["/act"]))
    nodes.append(_node("MatMul", ["/act", "w_out"], ["/outmm"]))
    nodes.append(_node("Add", ["b_out", "/outmm"], ["outputs"]))
    nodes.append(_node("Identity", ["target_length"], ["prednet_lengths"]))

    inits = {"embed": w["embed"], "w_enc": w["w_enc"], "b_enc": w["b_enc"], "w_pred": w["w_pred"],
             "b_pred": w["b_pred"], "w_out": w["w_out"], "b_out": w["b_out"]}
    for i, (W, R, B) in enumerate(w["lstm"]):
        inits.update({f"W{i}": W[None], f"R{i}": R[None], f"B{i}": B[None]})
    graph = (b"".join(_bytes(1, n) for n in nodes) + _bytes(2, "decoder_joint")
             + b"".join(_bytes(5, _tensor(n, a)) for n, a in inits.items())
             + _bytes(11, _value_info("encoder_outputs", 1, ["b", D, "t"]))
             + _bytes(11, _value_info("targets", 6, ["b", "u"]))
             + _bytes(11, _value_info("target_length", 6, ["b"]))
             + _bytes(11, _value_info("input_states_1", 1, [LAYERS, "b", H]))
             + _bytes(11, _value_info("input_states_2", 1, [LAYERS, "b", H]))
             + _bytes(12, _value_info("outputs", 1, ["b", "t", "u", V + NDUR]))
             + _bytes(12, _value_info("prednet_lengths", 6, ["b"]))
             + _bytes(12, _value_info("output_states_1", 1, [LAYERS, "b", H]))
             + _bytes(12, _value_info("output_states_2", 1, [LAYERS, "b", H])))
    model_bytes = _int(1, 8) + _bytes(7, graph) + _bytes(8, _bytes(1, "") + _int(2, 17))
    Path(path).write_bytes(model_bytes)


def test_onnx_proto_reads_the_decoder_graph(tmp_path):
    w = random_weights(7)
    path = tmp_path / "decoder_joint-model.onnx"
    write_decoder(path, w)
    g = onnx_proto.load(path)
    assert g["opsets"] == {"": 17}
    assert g["inputs"][:2] == ["encoder_outputs", "targets"]
    got = tn.check_graph(g)
    for name in ("embed", "w_enc", "b_enc", "w_pred", "b_pred", "w_out", "b_out"):
        np.testing.assert_array_equal(got[name], w[name])
    for (W, R, B), (W2, R2, B2) in zip(w["lstm"], got["lstm"]):
        np.testing.assert_array_equal(W, W2)
        np.testing.assert_array_equal(R, R2)
        np.testing.assert_array_equal(B, B2)


@pytest.mark.parametrize("change", [dict(lstm_attrs={"clip": 3.0}),
                                    dict(lstm_attrs={"direction": "reverse"}),
                                    dict(activation="Tanh")])
def test_check_graph_refuses_other_graphs(tmp_path, change):
    path = tmp_path / "decoder.onnx"
    write_decoder(path, random_weights(3), **change)
    with pytest.raises(tn.GraphMismatch):
        tn.NumpyTdt.from_onnx(path)


@pytest.mark.parametrize("seed", range(5))
def test_onnxruntime_and_numpy_agree(tmp_path, seed):
    ort = pytest.importorskip("onnxruntime")
    w = random_weights(seed)
    path = tmp_path / "decoder_joint-model.onnx"
    write_decoder(path, w)
    onnx_dec = pp.OnnxTdt(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))
    np_dec = tn.NumpyTdt.from_onnx(path)
    rng = np.random.default_rng(seed)
    frames = rng.standard_normal((20, D)).astype(np.float32)
    onnx_dec.begin(frames, BLANK)
    np_dec.begin(frames, BLANK)
    for t in range(20):
        np.testing.assert_allclose(np_dec.step(t), onnx_dec.step(t), rtol=1e-5, atol=1e-5)
        if t % 3 != 2:
            token = int(rng.integers(0, BLANK))
            onnx_dec.commit(token)
            np_dec.commit(token)
            for a, b in zip(np_dec.state, onnx_dec.state):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    enc = (rng.standard_normal((1, D, 30)) * 2).astype(np.float32)
    m = model()
    assert m.decode_tokens(enc, np.array([30]), np_dec) == m.decode_tokens(enc, np.array([30]), onnx_dec)


def test_text_joins_word_pieces():
    m = model()
    m.vocab = {0: " hello", 1: " wor", 2: "ld", 3: ".", 4: " a"}
    assert m.text([0, 1, 2, 3, 4]) == "hello world. a"

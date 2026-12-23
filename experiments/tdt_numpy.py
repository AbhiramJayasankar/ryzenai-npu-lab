"""Parakeet TDT prediction + joint network in NumPy (experiment 016).

decoder_joint-model.onnx computes, for one encoder frame and the last emitted
token, the whole prediction network and joint network:

  prediction network (only depends on the last token and the LSTM state)
    e  = embed[last]                                   [640]   (1025 x 640 table, blank = 1024)
    h1, c1 = LSTM_1(e,  h1_prev, c1_prev)             hidden 640, ONNX gate order i, o, f, c
    h2, c2 = LSTM_2(h1, h2_prev, c2_prev)
  joint network
    enc  = frame @ W_enc + b_enc                       1024 -> 640
    pred = h2 @ W_pred + b_pred                        640 -> 640
    out  = relu(enc + pred) @ W_out + b_out            640 -> 1030 (1024 tokens, blank, 5 durations)
  outputs: out, output_states_1 = [h1; h2], output_states_2 = [c1; c2]

The ONNX path runs all of it for every decoding step (~100 calls per 10 s).
Here the encoder projection is one matmul for all frames of a piece, the
prediction network runs only when a token is emitted (its inputs do not change
otherwise), and each step is only the joint's add, ReLU and 640 x 1030 product.

Weights come straight from the ONNX initializers (FP32); `from_onnx` checks the
graph against the structure above and refuses anything else.
"""

import numpy as np

import onnx_proto


class GraphMismatch(ValueError):
    """The ONNX graph is not the structure this decoder reproduces."""


def sigmoid(x):
    with np.errstate(over="ignore"):
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


class NumpyTdt:
    """TDT prediction + joint network with the same step interface as the ONNX joint.

    begin(frames) once per piece, then step(t) -> logits [vocab + durations];
    commit(token) after a non-blank token was emitted.
    """

    def __init__(self, embed, lstm, w_enc, b_enc, w_pred, b_pred, w_out, b_out):
        """embed [V, E]; lstm: list of (W [4H, in], R [4H, H], B [8H]) in ONNX layout;
        joint weights in MatMul layout (x @ W)."""
        f32 = np.float32
        self.hidden = lstm[0][1].shape[1]
        self.layers = len(lstm)
        H = self.hidden
        # Layer 1's input is one of V embedding rows, so its input term and both
        # biases are tabulated once: gates1 = table[last] + h1 @ R1^T.
        W1, R1, B1 = (np.asarray(a, f32) for a in lstm[0])
        self.table = (np.asarray(embed, f32) @ W1.T + (B1[:4 * H] + B1[4 * H:])).astype(f32)
        self.r1 = np.ascontiguousarray(R1.T)
        # Deeper layers: one product with [x, h] @ [W; R]^T.
        self.wr = []
        for W, R, B in lstm[1:]:
            W, R, B = (np.asarray(a, f32) for a in (W, R, B))
            self.wr.append((np.ascontiguousarray(np.concatenate([W, R], axis=1).T), B[:4 * H] + B[4 * H:]))
        self.w_enc = np.ascontiguousarray(w_enc, f32)
        self.b_enc = np.asarray(b_enc, f32)
        self.w_pred = np.ascontiguousarray(w_pred, f32)
        self.b_pred = np.asarray(b_pred, f32)
        self.w_out = np.ascontiguousarray(w_out, f32)
        self.b_out = np.asarray(b_out, f32)
        self.vocab_size = self.table.shape[0]  # tokens + blank
        self.state_shape = (self.layers, 1, H)

    # -- loading ----------------------------------------------------------
    @classmethod
    def from_onnx(cls, path):
        g = onnx_proto.load(path)
        return cls(**check_graph(g))

    # -- the network --------------------------------------------------------
    @staticmethod
    def _cell(gates, c, H):
        # ONNX LSTM gate order: input, output, forget, cell (default activations).
        s = sigmoid(gates[:3 * H])
        c = s[2 * H:] * c + s[:H] * np.tanh(gates[3 * H:])
        return s[H:2 * H] * np.tanh(c), c

    def predict(self, last, h, c):
        """Prediction network for token `last` from state (h, c) [layers, H].
        Returns (pred projection [640], new h, new c)."""
        H = self.hidden
        h_new = np.empty_like(h)
        c_new = np.empty_like(c)
        x, c_new[0] = self._cell(self.table[last] + h[0] @ self.r1, c[0], H)
        h_new[0] = x
        for k, (wr, b) in enumerate(self.wr, 1):
            x, c_new[k] = self._cell(np.concatenate([x, h[k]]) @ wr + b, c[k], H)
            h_new[k] = x
        return self.b_pred + x @ self.w_pred, h_new, c_new

    # -- step interface used by parakeet_pipeline.Parakeet.decode_tokens ------
    def begin(self, frames, blank):
        """frames: [T, 1024] encoder frames of one piece."""
        self.enc = frames @ self.w_enc + self.b_enc
        self.h = np.zeros((self.layers, self.hidden), np.float32)
        self.c = np.zeros((self.layers, self.hidden), np.float32)
        self.last = blank
        self.pred = None

    def step(self, t):
        if self.pred is None:  # the prediction network's inputs changed (start or a new token)
            self.pred, self.h_next, self.c_next = self.predict(self.last, self.h, self.c)
        z = self.enc[t] + self.pred
        np.maximum(z, 0, out=z)
        return self.b_out + z @ self.w_out

    def commit(self, token):
        self.h, self.c, self.last, self.pred = self.h_next, self.c_next, token, None

    @property
    def state(self):
        """Committed LSTM state as (output_states_1, output_states_2) [layers, 1, H]."""
        return self.h[:, None, :].copy(), self.c[:, None, :].copy()


# -- graph check -----------------------------------------------------------------

def check_graph(g):
    """Verify that the ONNX graph is exactly embedding -> LSTM x N -> joint, and return
    the weights for NumpyTdt. Raises GraphMismatch otherwise."""
    nodes, init = g["nodes"], g["initializers"]
    by_out = {o: n for n in nodes for o in n["outputs"]}
    consts = {n["outputs"][0]: n["attrs"].get("value") for n in nodes if n["op"] == "Constant"}

    def fail(msg):
        raise GraphMismatch(f"decoder graph: {msg}")

    def src(name, *ops):
        """Producer of `name`, skipping the shape-only ops in `ops` (input 0 followed)."""
        n = by_out.get(name)
        while n is not None and n["op"] in ops:
            n = by_out.get(n["inputs"][0])
        return n

    def const(name):
        if name in consts:
            return np.asarray(consts[name]).ravel().tolist()
        if name in init:
            return init[name].ravel().tolist()
        fail(f"{name} is not a constant")

    allowed = {"Constant", "Cast", "Gather", "Transpose", "Slice", "LSTM", "Squeeze", "Unsqueeze",
               "Concat", "MatMul", "Add", "Relu", "Identity"}
    extra = sorted({n["op"] for n in nodes} - allowed)
    if extra:
        fail(f"unexpected operators {extra}")
    if any(n["domain"] not in ("", "ai.onnx") for n in nodes):
        fail("custom-domain operator")

    # Output layer: outputs = Add(b_out, MatMul(Relu(Add(enc, pred)), W_out))
    def affine(name):
        n = by_out.get(name)
        if n is None or n["op"] != "Add":
            fail(f"{name} is not an Add")
        a, b = n["inputs"]
        mm, bias = (by_out.get(b), a) if a in init else (by_out.get(a), b)
        if bias not in init or mm is None or mm["op"] != "MatMul" or mm["inputs"][1] not in init:
            fail(f"{name} is not bias + x @ W")
        return mm["inputs"][0], init[mm["inputs"][1]], init[bias]

    x, w_out, b_out = affine("outputs")
    relu = by_out.get(x)
    if relu is None or relu["op"] != "Relu":
        fail("joint activation is not Relu")
    add = by_out.get(relu["inputs"][0])
    if add is None or add["op"] != "Add":
        fail("joint does not add the two projections")
    branches = {}
    for name in add["inputs"]:
        un = by_out.get(name)
        if un is None or un["op"] != "Unsqueeze":
            fail("joint projections are not broadcast with Unsqueeze")
        branches[const(un["inputs"][1])[0]] = un["inputs"][0]
    if set(branches) != {1, 2}:
        fail("unexpected broadcast axes in the joint")
    enc_in, w_enc, b_enc = affine(branches[2])  # [B, T, 1, 640]: encoder side
    pred_in, w_pred, b_pred = affine(branches[1])  # [B, 1, U, 640]: prediction side
    tr = by_out.get(enc_in)
    if tr is None or tr["op"] != "Transpose" or tr["inputs"][0] != "encoder_outputs" \
            or tr["attrs"].get("perm") != [0, 2, 1]:
        fail("encoder side is not encoder_outputs transposed to [B, T, D]")

    # Prediction network: walk the LSTM stack back to the embedding.
    lstms = []
    n = src(pred_in, "Transpose", "Squeeze")
    while n is not None and n["op"] == "LSTM":
        lstms.append(n)
        n = src(n["inputs"][0], "Transpose", "Squeeze")
    if n is None or n["op"] != "Gather" or n["inputs"][0] not in init:
        fail("prediction network does not start with an embedding Gather")
    cast = by_out.get(n["inputs"][1])
    if cast is None or cast["op"] != "Cast" or cast["inputs"][0] != "targets":
        fail("embedding is not indexed by targets")
    embed = init[n["inputs"][0]]
    lstms.reverse()
    weights = []
    for k, ls in enumerate(lstms):
        attrs = {a: v for a, v in ls["attrs"].items() if a != "hidden_size"}
        direction = attrs.pop("direction", "forward")
        if attrs or direction != "forward":
            fail(f"LSTM {k} has non-default attributes {sorted(ls['attrs'])}")
        ins = ls["inputs"] + [""] * (8 - len(ls["inputs"]))
        if ins[4] or ins[7]:
            fail(f"LSTM {k} uses sequence lengths or peepholes")
        W, R, B = (init.get(i) for i in ins[1:4])
        if W is None or R is None or B is None or W.shape[0] != 1:
            fail(f"LSTM {k} weights are not single-direction initializers")
        H = int(ls["attrs"]["hidden_size"])
        if W.shape[1] != 4 * H or R.shape[1:] != (4 * H, H) or B.shape[1] != 8 * H:
            fail(f"LSTM {k} weight shapes {W.shape} {R.shape} {B.shape}")
        # Initial states are layer k of input_states_1 / input_states_2.
        for idx, which in ((5, "input_states_1"), (6, "input_states_2")):
            sl = by_out.get(ins[idx])
            if sl is None or sl["op"] != "Slice" or sl["inputs"][0] != which:
                fail(f"LSTM {k} initial state is not a slice of {which}")
            starts, ends, axes = (const(i) for i in sl["inputs"][1:4])
            if (starts, ends, axes) != ([k], [k + 1], [0]):
                fail(f"LSTM {k} reads layer {starts}:{ends} of {which}")
        weights.append((W[0], R[0], B[0]))
    if not lstms:
        fail("no LSTM in the prediction network")
    for name, idx in (("output_states_1", 1), ("output_states_2", 2)):
        cat = by_out.get(name)
        if cat is None or cat["op"] != "Concat" or cat["attrs"].get("axis") != 0 \
                or cat["inputs"] != [ls["outputs"][idx] for ls in lstms]:
            fail(f"{name} is not the LSTM states concatenated in layer order")
    if embed.shape[1] != weights[0][0].shape[1]:
        fail("embedding width does not match the first LSTM")
    return dict(embed=embed, lstm=weights, w_enc=w_enc, b_enc=b_enc, w_pred=w_pred, b_pred=b_pred,
                w_out=w_out, b_out=b_out)

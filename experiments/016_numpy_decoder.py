"""Experiment 016: NumPy TDT decoder vs decoder_joint-model.onnx on the 210 evaluation utterances.

Stages (repository root; the CPU FP32 encoder `encoder-model.onnx`, as in experiment 011):
  python experiments/016_numpy_decoder.py encode            # features + encoder once per utterance
  python experiments/016_numpy_decoder.py decode --decoder onnx --runs 3
  python experiments/016_numpy_decoder.py decode --decoder numpy --runs 3
  python experiments/016_numpy_decoder.py compare --tag laptop [--machine "..."] [--notice]

Each decoder is timed in its own process, so that neither ONNX Runtime's
threads nor OpenBLAS's threads are left spinning while the other runs. A run
decodes all utterances once; the per-utterance times of each run are kept.

Writes cache/parakeet/016_enc/*.npy (encoder outputs, not committed),
cache/parakeet/results/016_<decoder>.json (tokens and times) and
experiments/016_results_<tag>.json (summary and every utterance that differs).
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parakeet_pipeline as pp  # noqa: E402

ENC_DIR = pp.CACHE / "016_enc"
RESULTS = pp.CACHE / "results"
HERE = Path(__file__).resolve().parent


def items():
    return json.loads((pp.CACHE / "eval.json").read_text())


def encode(args):
    model = pp.Parakeet(args.encoder, threads=args.threads)
    ENC_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i, x in enumerate(items()):
        feats, lens = model.features(pp.load_audio(pp.ROOT / x["wav"]))
        enc, enc_len = model.encode(feats, lens)
        np.save(ENC_DIR / f"{x['id']}.npy", np.ascontiguousarray(enc[0, :, :int(enc_len[0])]))
        if i % 50 == 0:
            print(f"{i:4d} {x['seconds']:5.1f} s -> {int(enc_len[0])} frames", flush=True)
    print(f"encoded {i + 1} utterances in {time.perf_counter() - t0:.0f} s")


def load_model(decoder, threads=None):
    """Parakeet with only what decoding needs (vocabulary and the chosen decoder)."""
    m = pp.Parakeet.__new__(pp.Parakeet)
    with open(pp.MODEL_DIR / "vocab.txt", encoding="utf-8") as f:
        pairs = (line.rstrip("\n").split(" ") for line in f)
        m.vocab = {int(i): tok.replace("▁", " ") for tok, i in pairs}
    m.blank = next(i for i, t in m.vocab.items() if t == "<blk>")
    m.vocab_size = len(m.vocab)
    path = pp.MODEL_DIR / "decoder_joint-model.onnx"
    if decoder == "onnx":
        m.joint = pp.OnnxTdt(pp.session(path, ["CPUExecutionProvider"], threads=threads))
    else:
        from tdt_numpy import NumpyTdt
        m.joint = NumpyTdt.from_onnx(path)
    return m


def decode(args):
    t0 = time.perf_counter()
    model = load_model(args.decoder, args.threads)
    load_s = time.perf_counter() - t0
    data = [(x, np.load(ENC_DIR / f"{x['id']}.npy")) for x in items()]
    for x, enc in data[:3]:  # warm-up
        model.decode_tokens(enc[None], np.array([enc.shape[1]]))
    times = np.zeros((args.runs, len(data)))
    tokens = {}
    for r in range(args.runs):
        for i, (x, enc) in enumerate(data):
            t = time.perf_counter()
            tok = model.decode_tokens(enc[None], np.array([enc.shape[1]]))
            times[r, i] = time.perf_counter() - t
            if r == 0:
                tokens[x["id"]] = tok
            elif tokens[x["id"]] != tok:
                raise RuntimeError(f"{x['id']}: run {r} gave other tokens than run 0")
        print(f"{args.decoder} run {r}: {times[r].sum():.2f} s for {len(data)} utterances", flush=True)
    # One more pass, not timed above: decoding steps per utterance and, for NumPy, the time
    # spent in the prediction network (the LSTM, run once per emitted token).
    steps, predict_s, joint = [], [], model.joint
    step, predict = joint.step, getattr(joint, "predict", None)
    count, spent = [0], [0.0]

    def counted(t):
        count[0] += 1
        return step(t)

    def timed(*a):
        t = time.perf_counter()
        out = predict(*a)
        spent[0] += time.perf_counter() - t
        return out

    joint.step = counted
    if predict is not None:
        joint.predict = timed
    for x, enc in data:
        count[0], spent[0] = 0, 0.0
        model.decode_tokens(enc[None], np.array([enc.shape[1]]))
        steps.append(count[0])
        predict_s.append(spent[0])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"decoder": args.decoder, "load_s": load_s, "threads": args.threads,
           "ids": [x["id"] for x, _ in data], "seconds": [x["seconds"] for x, _ in data],
           "frames": [int(e.shape[1]) for _, e in data], "times": times.tolist(), "tokens": tokens,
           "steps": steps, "predict_s": predict_s if predict is not None else None,
           "hyp": {x["id"]: model.text(tokens[x["id"]]) for x, _ in data}}
    (RESULTS / f"016_{args.decoder}.json").write_text(json.dumps(out))


def first_difference(uid):
    """Replay both decoders on one utterance and describe the first step where they part."""
    enc = np.load(ENC_DIR / f"{uid}.npy")
    models = {d: load_model(d) for d in ("onnx", "numpy")}
    traces = {}
    for d, m in models.items():
        steps = []
        step = m.joint.step

        def logged(t, step=step, steps=steps):
            out = step(t)
            steps.append((t, out.copy()))
            return out

        m.joint.step = logged
        m.decode_tokens(enc[None], np.array([enc.shape[1]]))
        traces[d] = steps
    V = models["onnx"].vocab_size
    for k, ((ta, a), (tb, b)) in enumerate(zip(traces["onnx"], traces["numpy"])):
        ia, ib = (int(a[:V].argmax()), int(a[V:].argmax())), (int(b[:V].argmax()), int(b[V:].argmax()))
        if ta != tb or ia != ib:
            top = np.sort(a[:V])[-2:]
            dtop = np.sort(a[V:])[-2:]
            return {"step": k, "frame": ta, "onnx": {"token": ia[0], "duration": ia[1]},
                    "numpy": {"token": ib[0], "duration": ib[1]},
                    "onnx_token_top2_gap": float(top[1] - top[0]), "onnx_duration_top2_gap": float(dtop[1] - dtop[0]),
                    "max_abs_logit_diff": float(np.abs(a - b).max())}
    return {"step": None, "note": "same steps; outputs differ in length"}


def stats(times, seconds):
    """times [runs, utterances] -> per-utterance and per-10-s figures (median and spread over runs)."""
    per_utt = np.median(times, axis=0)  # median over runs, per utterance
    run_medians = np.median(times, axis=1)
    per10 = times.sum(axis=1) / seconds.sum() * 10.0  # one value per run
    return {
        "per_utterance_ms": {"median": 1e3 * float(np.median(per_utt)),
                             "p10": 1e3 * float(np.percentile(per_utt, 10)),
                             "p90": 1e3 * float(np.percentile(per_utt, 90)),
                             "run_medians": [1e3 * float(v) for v in run_medians]},
        "per_10s_ms": {"median": 1e3 * float(np.median(per10)), "min": 1e3 * float(per10.min()),
                       "max": 1e3 * float(per10.max()), "runs": [1e3 * float(v) for v in per10]},
        "total_s_per_run": [float(v) for v in times.sum(axis=1)],
    }


def compare(args):
    res = {d: json.loads((RESULTS / f"016_{d}.json").read_text()) for d in ("onnx", "numpy")}
    ids = res["onnx"]["ids"]
    assert ids == res["numpy"]["ids"]
    seconds = np.array(res["onnx"]["seconds"])
    differ = [u for u in ids if res["onnx"]["tokens"][u] != res["numpy"]["tokens"][u]]
    t_onnx, t_np = (np.array(res[d]["times"]) for d in ("onnx", "numpy"))
    ratio = np.median(t_onnx, axis=0) / np.median(t_np, axis=0)
    refs = {x["id"]: x["text"] for x in items()}
    wers = {d: pp.wer([refs[u] for u in ids], [res[d]["hyp"][u] for u in ids])[0] for d in res}
    ntok = np.array([len(res["onnx"]["tokens"][u]) for u in ids])
    summary = {
        "machine": args.machine or platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "numpy_version": np.__version__, "onnxruntime_version": __import__("onnxruntime").__version__,
        "utterances": len(ids), "audio_s": float(seconds.sum()),
        "tokens_total": int(ntok.sum()), "frames_total": int(sum(res["onnx"]["frames"])),
        "identical_token_sequences": len(ids) - len(differ), "differ": len(differ),
        "wer_onnx": wers["onnx"], "wer_numpy": wers["numpy"],
        "load_s": {d: res[d]["load_s"] for d in res},
        "onnx": stats(t_onnx, seconds), "numpy": stats(t_np, seconds),
        "speedup_per_utterance": {"median": float(np.median(ratio)), "min": float(ratio.min()),
                                  "max": float(ratio.max())},
    }
    summary["speedup_per_10s"] = summary["onnx"]["per_10s_ms"]["median"] / summary["numpy"]["per_10s_ms"]["median"]
    steps = np.array(res["onnx"]["steps"])
    assert steps.tolist() == res["numpy"]["steps"]
    per10 = 10.0 / seconds.sum()
    summary["steps"] = {"total": int(steps.sum()), "per_10s": float(steps.sum() * per10),
                        "emitted_per_10s": float(ntok.sum() * per10),
                        "share_of_steps_that_emit": float(ntok.sum() / steps.sum()),
                        "onnx_ms_per_step": 1e3 * float(np.median(t_onnx.sum(axis=1)) / steps.sum()),
                        "numpy_predict_ms_per_token": 1e3 * float(sum(res["numpy"]["predict_s"]) / ntok.sum()),
                        "numpy_share_in_predict": float(sum(res["numpy"]["predict_s"])
                                                        / np.median(t_np.sum(axis=1)))}
    summary["differences"] = {u: first_difference(u) for u in differ}
    (HERE / f"016_results_{args.tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = json.dumps(summary, separators=(",", ":"))
    print(json.dumps(summary, indent=1))
    if args.notice:  # GitHub Actions annotation, readable from the check run
        print("::notice title=016 summary::" + text.replace("%", "%25").replace("\n", "%0A"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--encoder", default="encoder-model.onnx")
    e.add_argument("--threads", type=int, default=None)
    d = sub.add_parser("decode")
    d.add_argument("--decoder", choices=("onnx", "numpy"), required=True)
    d.add_argument("--runs", type=int, default=3)
    d.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op threads (onnx only)")
    c = sub.add_parser("compare")
    c.add_argument("--tag", default="local", help="writes experiments/016_results_<tag>.json")
    c.add_argument("--machine", default=None)
    c.add_argument("--notice", action="store_true")
    args = ap.parse_args()
    {"encode": encode, "decode": decode, "compare": compare}[args.stage](args)


if __name__ == "__main__":
    main()

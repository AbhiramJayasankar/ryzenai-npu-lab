# Experiment 016: NumPy TDT decoder

Parakeet's TDT greedy decoding called `decoder_joint-model.onnx` once per
decoding step. This experiment reimplements that network in NumPy with the
weights read from the same ONNX file, and checks it against the ONNX decoder on
the 210 evaluation utterances of [experiment 011](011_parakeet_npu.md). It is
issue #1. (The issue names the write-up 013; that number was already taken.)

Result, measured on a cloud CPU (GitHub-hosted runner), not on the laptop:

* **Output:** identical token sequences for all 210 utterances, so the WER is
  unchanged (2.19%, the same as experiment 011's CPU FP32 figure).
* **Speed:** 1.56x faster per 10 s of audio (27.7 ms to 17.8 ms), not the 3x
  the issue aimed for. On LibriSpeech, 90% of decoding steps emit a token, and
  every emitted token needs the LSTM anyway, so skipping the LSTM on blank
  steps saves little. The gain comes from reading fewer weights per step. Why
  3x is out of reach with exact FP32 arithmetic is explained below.

Nothing in this experiment runs on the NPU.

## The decoder graph

`decoder_joint-model.onnx` (model-v1 release, SHA-256 `cbb52a07…d8191`, the file
NPU Dictate ships) has 42 nodes, opset 17, all FP32:

| Part | Nodes | Shapes |
| --- | --- | --- |
| Embedding | `Cast(targets)` → `Gather(embed)` → `Transpose` | table 1025 × 640 (blank = 1024) |
| LSTM layer 1 | `Slice` of `input_states_1/2` at layer 0 → `LSTM` → `Squeeze` | W 2560 × 640, R 2560 × 640, B 5120, hidden 640 |
| LSTM layer 2 | `Slice` at layer 1 → `LSTM` → `Squeeze` | same sizes |
| New states | `Concat` of each layer's h (and c), axis 0 | `output_states_1/2`: 2 × B × 640 |
| Encoder projection | `Transpose(encoder_outputs)` → `MatMul` → `Add(bias, ·)` | 1024 → 640 |
| Prediction projection | `Transpose` → `MatMul` → `Add(bias, ·)` | 640 → 640 |
| Joint | `Unsqueeze` both (axes 2 and 1) → `Add` → `Relu` → `MatMul` → `Add(bias, ·)` | 640 → 1030 (1024 tokens, blank, durations 0-4) |
| | `Identity(target_length)` → `prednet_lengths` | unused |

Both LSTMs use only `hidden_size`: forward direction, gate order i, o, f, c,
sigmoid/tanh/tanh, no clip, no peepholes, no sequence lengths, and both bias
halves added. Nothing in the graph needs approximating.

## Implementation

* [`onnx_proto.py`](onnx_proto.py) reads the graph and initializers with the
  standard library and NumPy. The `onnx` package is not part of the app's
  runtime, so the decoder does not need it.
* [`tdt_numpy.py`](tdt_numpy.py): `NumpyTdt.from_onnx()` first checks the graph
  against the structure above (operators, wiring, LSTM attributes and state
  slices) and refuses anything else. Per piece, the encoder projection for all
  frames is one matmul. The prediction network runs only when its inputs change,
  which is at the start and after each emitted token. Each step is then the
  joint's add, ReLU and 640 × 1030 product. Layer 1's input term
  (`embed @ W1ᵀ + both biases`) is tabulated once per token at load time
  (10.5 MB), and layer 2 does one product with `[x, h] @ [W2; R2]ᵀ`.
* [`parakeet_pipeline.py`](parakeet_pipeline.py): `Parakeet(..., decoder="numpy")`
  picks it, and `decoder="onnx"` stays the default. The file name argument moved
  to `decoder_file`. Both decoders run through one greedy loop
  (`decode_tokens`): blank, durations and `MAX_TOKENS_PER_STEP` are unchanged
  (a test runs the old loop, kept verbatim, against the new one).
* [`tests/test_tdt_numpy.py`](../tests/test_tdt_numpy.py) runs without any model
  download. It checks the NumPy step on tiny random weights against a reference
  written from the ONNX operator definitions, the greedy loop against the old
  loop (including the 10-token cap), and `onnx_proto` and the graph check on a
  hand-written ONNX file with the same graph. Where onnxruntime is installed,
  it also checks ONNX Runtime against NumPy on that file.

The order of floating-point operations is not bit-for-bit the same as ONNX
Runtime's. ONNX Runtime uses its own GEMM and its own sigmoid/tanh
approximations, and the tabulated layer-1 term adds the biases in another
order. On random encoder frames, the logits differ by less than 1e-6 of their
range (at most 4e-7). That never changed an argmax on the 210 utterances.

## Results (cloud CPU)

[`016_numpy_decoder.py`](016_numpy_decoder.py) encodes every utterance once with
the CPU FP32 encoder (`encoder-model.onnx`), then decodes all 210 three times
with each decoder, each decoder in its own process. Raw numbers:
[`016_results_cloud.json`](016_results_cloud.json).

Machine: GitHub-hosted `ubuntu-latest` runner, AMD EPYC 9V74, 4 vCPU, 32 MB L3;
Python 3.13.18, NumPy 2.5.3 (OpenBLAS), onnxruntime 1.30.0. Files: decoder,
`nemo128.onnx` and `vocab.txt` from the model-v1 release; encoder from
`istupakov/parakeet-tdt-0.6b-v2-onnx` (SHA-256 `81107a68…` + `.data` `82da3f86…`).
Audio: 210 utterances, 28.8 min.

| | ONNX decoder | NumPy decoder |
| --- | --- | --- |
| Identical token sequences | | 210 of 210 |
| WER (both) | 2.19% | 2.19% |
| Per 10 s of audio, median of 3 runs (min-max) | 27.7 ms (27.5-28.2) | 17.8 ms (17.7-18.1) |
| Per utterance, median (run medians) | 17.3 ms (17.1-18.1) | 11.0 ms (11.0-11.3) |
| Per utterance, 10th-90th percentile | 8.0-42.8 ms | 5.1-28.8 ms |
| Load | 0.11 s | 0.08 s |

Speed-up: 1.56x per 10 s of audio; per utterance median 1.51x (1.25x to 2.53x).

An earlier run used the decoder and preprocessor from Hugging Face. Those files
have since been re-exported (decoder SHA-256 `4ded50ac…`). On an Intel Xeon
6975P-C runner that run also gave 210 of 210 identical sequences, at 1.48x
(39.9 ms to 26.9 ms per 10 s), with a WER of 2.10% for both decoders.

### Why not 3x

| Per 10 s of audio | |
| --- | --- |
| Decoding steps (ONNX calls) | 60.2 |
| Emitted tokens | 54.5 (90.5% of steps) |
| ONNX time per step | 0.46 ms |
| NumPy LSTM time per emitted token | 0.28 ms (86% of the NumPy decoder's time) |

The issue assumed about 100 steps per 10 s, most of them blank. On
LibriSpeech, TDT emits a token on 9 of 10 steps and skips frames with its
duration output, so there are only about 60 steps, and the LSTM must still run
on 54 of them. The NumPy decoder can be at most as fast as its LSTM step
allows. An emitted token reads 21 MB of FP32 weights in the NumPy decoder (R1
6.5 MB, `[W2; R2]` 13 MB, the prediction projection 1.6 MB), and every step
reads the 2.6 MB output layer. An ONNX call reads about 33 MB (all four LSTM
matrices, both projections and the output layer). Per 10 s of audio that is
about 1.3 GB against 2.0 GB, a ratio of about 1.5, which is the speed-up
measured. A real 3x needs fewer bytes per token, for example BF16 or int8
weights for the LSTM, which would no longer give identical output. The issue
rules that out.

The laptop may come out differently. ONNX Runtime's per-call overhead counts
for more there: the issue measured about 1 ms per call, against 0.46 ms on this
runner. The 16 MB L3 cannot hold the 21 MB of LSTM weights either. Dictated
speech, with pauses, may also have more blank steps than LibriSpeech.

## Repeat on the laptop

Use the parakeet-stt venv (NumPy and onnxruntime) as in experiment 011, with
the model in `..\parakeet-stt\model` and `cache\parakeet\eval.json` from
`011_prepare_data.py`. Nothing runs on the NPU.

```powershell
$venv = "..\parakeet-stt\.venv\Scripts\python"
& $venv experiments\016_numpy_decoder.py encode
& $venv experiments\016_numpy_decoder.py decode --decoder onnx --runs 3
& $venv experiments\016_numpy_decoder.py decode --decoder numpy --runs 3
& $venv experiments\016_numpy_decoder.py compare --tag laptop --machine "Ryzen 9 8945HS"
```

`compare` writes `016_results_laptop.json` and, for any utterance that differs,
the first step where the decoders part, with the ONNX decoder's top-two gaps
(to tell an argmax tie from a real difference). The cloud run can be repeated
from the Actions tab ("NumPy decoder evaluation", run manually; it downloads
2.7 GB of model and 346 MB of LibriSpeech on a GitHub-hosted runner).

NPU Dictate still uses the ONNX decoder. Switching it is one argument in
`apps/npu_dictate/engine.py` (`pp.Parakeet(enc, model_dir=bundle, decoder="numpy")`),
best decided after the laptop numbers. The app's own process also runs ONNX
Runtime (preprocessor, encoder prefix), whose worker threads can take time from
OpenBLAS's. The timings here keep the two in separate processes.

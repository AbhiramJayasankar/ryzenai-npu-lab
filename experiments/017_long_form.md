# Experiment 017: what cutting long dictations into 10 s pieces costs

## Question

The NPU encoder program holds 10.24 s, so NPU Dictate cuts a dictation into
pieces of at most 10 s and transcribes each one alone
([`chunker.py`](../apps/npu_dictate/chunker.py)). How much accuracy does that
cost, and does another way of cutting or joining the pieces get it back
([issue #3](https://github.com/AbhiramJayasankar/ryzenai-npu-lab/issues/3))?

## Short answer

**A better cut point gets most of the loss back, and it is now in the app.** On 30
speakers that were not used to choose it, long recordings go from
2.09% to 1.92% WER (1610 to 1480 errors in 76980 words; 95% interval of the
difference -0.28 to -0.07 points). Cutting between sentences, as LibriSpeech itself
was cut, gives 1.89%. The price is 7% more pieces for the NPU.

Overlapping the pieces and carrying the decoder on from one piece to the next, the
two other ideas in the issue, make it worse: the model then sometimes skips to the
next sentence.

With steady noise 15 dB below the speech the gain is too small to be sure of
(2.80% to 2.71%, -0.32 to +0.13).

## Setup

* **Recordings.** Consecutive utterances of one LibriSpeech test-clean chapter,
  joined into recordings of 30 to 90 s: 314 recordings, 5.2 hours, 40 speakers
  (11 minutes at the ends of chapters were too short and left out). Three
  versions: *natural* (as read), *tight* (every pause longer than 0.2 s
  shortened to 0.2 s, so the app rarely finds the 0.6 s pause it looks for and
  has to cut at 10 s) and *noisy* (tight, plus steady computer-made noise 15 dB
  below the speech).
* **Speakers.** The split of experiment 011: the method was chosen on 10
  speakers and then measured on the other 30.
* **Recognizer.** The CPU pipeline with the FP32 encoder (`encoder-model.onnx`),
  which has the NPU encoder's WER (experiment 012), and the decoder and
  preprocessor that NPU Dictate ships. Nothing ran on an NPU. Pieces are fed
  through the app's own `Chunker` in 30 ms blocks, and joined as the app does.
* **Machine.** GitHub-hosted `ubuntu-latest` runners with 4 vCPUs (different AMD
  EPYC and Intel Xeon models), onnxruntime 1.30.0, NumPy 2.5.3. All times below are
  **cloud CPU** times and only comparable within a table.
* **References.** *Whole* sends the recording to the encoder in one go.
  *Original utterances* cuts where LibriSpeech was cut, between sentences, with
  pieces up to 35 s. The issue expected *whole* to be the upper bound, but it
  isn't: on long audio the model now and then skips a stretch of speech.
  The original utterances are the fair one.

WER is over normalized words. "Hard-cut WER" counts only the reference words that
lie in pieces which the old rule cut at 10 s, the same words for every method.
Intervals are 95% bootstrap intervals over speakers of the difference from the old
rule.

## The 30 speakers not used to choose the method

474 recordings of 7.4 hours in total, 76980 words (natural and tight), and 237 noisy ones.

| Method | Natural | Tight | Both | Both, difference from old | Hard-cut WER | Format | Noisy | Pieces per min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old rule: quietest 30 ms of the last 3 s | 2.11% | 2.07% | 2.09% |  | 2.15% | 5.39% | 2.80% | 7.58 |
| **New rule: longest gap of the last 5 s** | 1.87% | 1.98% | 1.92% | -0.28 to -0.07 | 1.91% | 4.38% | 2.71% | 8.10 |
| *Original utterances* | 1.88% | 1.90% | 1.89% | -0.33 to -0.09 | 1.88% | 0.00% | 2.21% | 8.63 |
| *Whole recording* | 2.49% | 1.81% | 2.15% | -0.35 to +0.58 | 1.99% | 3.97% | 1.93% | 1.07 |
| Old rule, but any 0.3 s pause ends a piece | 2.06% | 2.08% | 2.08% | -0.11 to +0.06 | 2.09% | 5.38% | 2.88% | 7.95 |
| Old rule, decoder state carried on | 2.87% | 3.06% | 2.96% | +0.59 to +1.20 | 2.91% | 5.86% | 3.72% | 7.58 |
| 1 s overlap, tokens aligned | 2.62% | 3.55% | 3.08% | +0.70 to +1.29 | 3.24% | 5.61% | 3.19% | 7.38 |
| 2 s of context, tokens aligned | 2.25% | 2.50% | 2.38% | +0.02 to +0.57 | 2.44% | 4.41% | 2.53% | 9.14 |

Natural and tight are the same speech in two versions. In natural speech the gain is clear
(-0.41 to -0.10 points), in tight speech alone it isn't certain (-0.21 to +0.02).

"Format" is the share of words that differ from the original-utterance transcript
when capitals and punctuation count too, so it also shows false sentence ends at
cuts.

## All methods, on the 10 speakers used to choose

Natural and tight together (154 recordings, 24574 words). "Skips" are places where
at least five reference words in a row are missing.

| Method | What it does | WER | Difference from old | Hard-cut WER | Skips | Pieces per min | Audio encoded, s per min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `old` | old rule: quietest 30 ms of the last 3 s | 2.04% |  | 2.17% | 0 | 7.60 | 60 |
| `whole` | whole recording, no cuts | 2.71% | -0.31 to +2.53 | 2.74% | 1 | 1.03 | 60 |
| `utterances` | original utterances | 1.86% | -0.29 to -0.07 | 1.90% | 0 | 8.09 | 60 |
| `gap_w5` | **new rule: longest gap (0.12 s or more) of the last 5 s** | 1.89% | -0.24 to -0.06 | 1.96% | 0 | 8.12 | 60 |
| `gap_w4` | the same over the last 4 s | 1.97% | -0.20 to +0.07 | 2.06% | 0 | 7.81 | 60 |
| `gap_w6` | the same over the last 6 s | 1.90% | -0.20 to -0.07 | 2.00% | 0 | 8.45 | 60 |
| `gap_floor2` | the new rule, a gap being below 2 times the noise floor | 1.85% | -0.29 to -0.10 | 1.91% | 0 | 8.13 | 60 |
| `smooth` | quietest 0.21 s of the last 3 s | 2.04% | -0.06 to +0.08 | 2.09% | 0 | 7.60 | 60 |
| `smooth_w5` | quietest 0.21 s of the last 5 s | 1.95% | -0.14 to -0.02 | 2.04% | 0 | 8.20 | 60 |
| `smooth10_w5` | quietest 0.3 s of the last 5 s | 2.00% | -0.15 to +0.11 | 2.12% | 1 | 8.22 | 60 |
| `pause_0.45` | a pause of 0.45 s ends a piece | 2.01% | -0.08 to +0.04 | 2.13% | 0 | 7.73 | 60 |
| `pause_0.3` | a pause of 0.3 s ends a piece | 2.03% | -0.07 to +0.05 | 2.12% | 0 | 8.01 | 60 |
| `pause_0.2` | a pause of 0.2 s ends a piece | 2.03% | -0.08 to +0.07 | 2.09% | 0 | 8.25 | 60 |
| `pause_0.3_gap_w5` | a pause of 0.3 s, and the new rule | 1.93% | -0.19 to -0.02 | 1.97% | 0 | 8.30 | 60 |
| `merge_1` | 1 s overlap, tokens aligned | 2.87% | +0.40 to +1.31 | 3.05% | 11 | 7.37 | 65 |
| `merge_2` | 2 s overlap, tokens aligned | 2.93% | +0.48 to +1.36 | 3.36% | 14 | 7.90 | 70 |
| `carry_hard` | decoder state carried on over cuts at 10 s | 2.80% | +0.45 to +1.15 | 2.72% | 11 | 7.60 | 60 |
| `carry_all` | decoder state carried on over every cut | 3.02% | +0.55 to +1.61 | 2.88% | 15 | 7.60 | 60 |
| `right` | encoder also hears what was recorded after the cut | 2.36% | +0.16 to +0.48 | 2.48% | 0 | 7.60 | 67 |
| `left1_carry` | encoder hears 1 s before the cut again, state carried on | 5.05% | +2.03 to +4.02 | 4.67% | 53 | 8.08 | 65 |
| `both1` | context on both sides (1 s before), fresh decoder at the cut | 26.12% | +19.98 to +28.77 | 26.98% | 360 | 8.30 | 75 |
| `both1_carry` | the same, state carried on | 2.95% | +0.29 to +1.61 | 3.17% | 15 | 8.30 | 75 |
| `both2_carry` | 2 s before, state carried on | 3.23% | +0.48 to +2.09 | 3.63% | 21 | 9.17 | 85 |
| `both2_warm_snap` | 2 s before from a quiet block, tokens split at the cut | 2.66% | +0.34 to +1.02 | 2.73% | 2 | 9.12 | 84 |
| `both2_align_snap` | the same, tokens aligned | 2.07% | -0.18 to +0.37 | 2.05% | 2 | 9.12 | 84 |
| `lead_0.3` | 0.3 s of silence before each piece | 2.99% | +0.51 to +1.43 | 3.29% | 16 | 7.74 | 60 |

Every result, by version of the recordings, is in
[`017_results_tune.json`](017_results_tune.json) and
[`017_results_eval.json`](017_results_eval.json).

## What was learned

* **Where a piece starts matters most.** The old rule cut at the quietest 30 ms
  of the last 3 s, which can be the short silence inside a word (before a "t" or a "k"). The middle of a longer gap is a safer place, and looking 5 s back finds
  one more often than 3 s (`gap_w4`, 4 s, gains half as much).
* **Overlap makes it worse.** An overlapping piece starts in the middle of speech, and
  then Parakeet sometimes writes nothing until the next sentence starts. With 1 s
  of overlap merged by aligning tokens this happened 11 times in 154
  recordings, with the app's own pieces
  never (in the larger set of 30 speakers: 52 times against 3 with the old rule and none with
  the new one). The best overlap variant (up to
  2 s before the cut, starting at a quiet block, plus what was recorded after the
  cut, tokens aligned) equals the old rule on the first 10 speakers, is worse on the other 30 and
  costs 21% more pieces. Only in noise does it do better than both rules.
* **Carrying the decoder's state on makes it worse too.** The encoder treats each
  piece as a new recording while the decoder is in the middle of a sentence, and
  where the two disagree the same skips appear. Starting a fresh decoder in the
  middle of an encoded piece (`both1`, `both2`) loses a quarter of all words or more.
* **A shorter pause threshold** (0.45, 0.3 or 0.2 s instead of 0.6 s) changes nothing
  measurable in natural speech and helps a little in tight speech, less than the new cut.
* **0.3 s of silence before a piece** hurts (`lead_0.3`), unlike the 0.3 s after it.
* **Noise is where most is still lost.** In the noisy version pieces cost far more against whole
  recordings (2.71% against 1.93%) than in quiet, and the new cut helps little there.
  On the first 10 speakers it seemed to help more (3.04% to 2.60%), which the other 30
  didn't confirm. Measuring the gap against the noise floor or the quietest stretch
  (`gap_floor*`, `gap_quiet*`) was better by no more than chance, so the simplest rule stayed.

## Cost

* **NPU work:** 7.58 pieces per minute become 8.10 (+7%), because a cut can now lie up to 5 s back
  instead of 3. The NPU program takes the same time for any piece, so that is 7% more NPU time. Every piece still fits the 10.24 s program with its padding.
* **Latency after you stop:** unchanged in kind. One last piece is transcribed after the
  second press, as before (median 640 ms with the old rule and 668 ms with the new one on a
  cloud CPU). A second one can only be waiting when you stop within the time one piece
  takes (about 0.25 s on the laptop, from the app's README) after a 10 s cut.
  This part is calculated, not measured on the laptop.

## Recommendation

Cut a piece that reaches 10 s in the middle of the longest gap without speech (at
least 0.12 s) of its last 5 s, and without such a gap at the quietest 0.12 s there.
`Chunker` does this now. Overlap, context and a carried decoder state are not worth
adding.

## Not measured

* The laptop: neither the NPU encoder nor a real microphone, room or dictation style.
  Read audiobook speech has cleaner gaps than someone thinking aloud.
* Speech in other accents and languages than test-clean's, music or other voices
  in the background.
* The noise is computer-made and steady, at one level.

## Reproduce

On GitHub: Actions, "Long-form evaluation" (about 80 minutes on ten runners for the 30 speakers).
On any machine with the model and LibriSpeech test-clean in
`cache/librispeech`, CPU only:

```powershell
$env:PARAKEET_MODEL_DIR = "..\parakeet-stt\model"
python experiments\017_long_form.py prepare
python experiments\017_long_form.py run --speakers eval --methods old,app,whole,utterances
python experiments\017_long_form.py report --speakers eval
```

`--limit 6` takes only the first recordings.

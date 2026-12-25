"""Experiment 017: what cutting a long dictation into pieces of at most 10 s costs
in accuracy, and which way of cutting or joining the pieces gets it back (issue #3).

CPU only: the FP32 encoder on ONNX Runtime stands in for the NPU encoder, whose WER
is the same (experiment 012). Every piece stays within the 10.24 s of the 1-block
NPU program, padding included.

  python experiments/017_long_form.py prepare                       # needs soundfile and LibriSpeech test-clean
  python experiments/017_long_form.py run --speakers tune --methods sweep [--shard 0/10]
  python experiments/017_long_form.py report --speakers tune

prepare joins consecutive utterances of one LibriSpeech test-clean chapter into
recordings of 30 to 90 s, in two versions: "natural" (the audio as read) and
"tight" (every pause longer than 0.2 s shortened to 0.2 s, so that the app never
finds the 0.6 s pause it looks for and has to cut at 10 s). The speakers are split as
in experiment 011: 10 to choose a method ("tune"), the other 30 to measure it ("eval").

run transcribes each recording with each method; report prints the tables and
writes experiments/017_results_<speakers>.json. "app" is the Chunker of
apps/npu_dictate itself; "old" is its rule up to version 1.2.0. A
third version of the recordings, "noisy", is "tight" with steady noise 15 dB below
the speech.
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "apps" / "npu_dictate")]
import chunker as ck  # noqa: E402

SR, BLOCK = ck.SR, ck.BLOCK
FRAME = 1280  # samples per encoder frame (80 ms)
PROGRAM = int(10.24 * SR)  # what the 1-block NPU program holds
SRC = ROOT / "cache" / "librispeech" / "LibriSpeech" / "test-clean"
OUT = ROOT / "cache" / "parakeet" / "longform"
TARGETS_S = (30, 45, 60, 75, 90)  # recording lengths, in turn
TIGHT_S = 0.2
SETS = ("natural", "tight")
NOISE_DB = 15
OLD_WINDOW = 100  # blocks: up to 1.2.0 the app cut at the quietest block of the last 3 s
NEAR_S = 1.5  # "near a cut": within this many seconds of it


# -- recordings ------------------------------------------------------------------
def shorten_pauses(x, keep_s=TIGHT_S, win_s=0.01):
    """x with every pause longer than keep_s cut down to keep_s (its two ends stay), and the
    kept stretches as (first, last + 1) samples of x."""
    w, keep = int(win_s * SR), int(round(keep_s / win_s))
    n = len(x) // w
    if n == 0:
        return x, [(0, len(x))]
    level = np.sqrt(np.mean(np.square(x[:n * w].reshape(n, w), dtype=np.float64), axis=1))
    quiet = level < max(3.0 * np.percentile(level, 5), 0.05 * np.percentile(level, 95))
    out, i, last = [], 0, 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if j - i > keep:
            a, b = (i + keep // 2) * w, (j - (keep - keep // 2)) * w
            out.append((last, a))
            last = b
        i = j
    out.append((last, len(x)))
    return np.concatenate([x[a:b] for a, b in out]), out


def add_noise(x):
    """Steady room-like noise (more low than high frequencies), NOISE_DB below the recording's level."""
    white = np.fft.rfft(np.random.default_rng(len(x)).normal(size=len(x)))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    noise = np.fft.irfft(white / np.sqrt(np.maximum(f, 50)), len(x))
    return (x + noise * ck.rms(x) / ck.rms(noise) * 10 ** (-NOISE_DB / 20)).astype(np.float32)


def speakers(which, items):
    every = sorted({x["speaker"] for x in items}, key=int)
    tune = every[::4]  # the speakers that experiment 011 kept out of its evaluation set
    return tune if which == "tune" else [s for s in every if s not in tune]


def group(lengths, targets, low=30.0, high=90.0):
    """Consecutive utterances (lengths in s) -> lists of indices, each low..high s long."""
    groups, cur, total, k = [], [], 0.0, 0
    for i, s in enumerate(lengths):
        if cur and total + s > high:
            if total >= low:
                groups.append(cur)
                k += 1
            cur, total = [], 0.0
        cur.append(i)
        total += s
        if total >= targets[k % len(targets)]:
            groups.append(cur)
            cur, total, k = [], 0.0, k + 1
    if total >= low:
        groups.append(cur)
    return groups


def prepare():
    import soundfile as sf

    OUT.mkdir(parents=True, exist_ok=True)
    items, dropped = [], 0.0
    turn = 0
    for spk in sorted((p.name for p in SRC.iterdir() if p.is_dir()), key=int):
        for trans in sorted((SRC / spk).glob("*/*.trans.txt")):
            utts = [line.split(" ", 1) for line in trans.read_text().splitlines()]
            audio = [sf.read(trans.parent / f"{u}.flac", dtype="float32") for u, _ in utts]
            assert all(rate == SR and a.ndim == 1 for a, rate in audio)
            audio = [a for a, _ in audio]
            lengths = [len(a) / SR for a in audio]
            groups = group(lengths, TARGETS_S[turn % 5:] + TARGETS_S[:turn % 5])
            turn += 1
            dropped += sum(lengths) - sum(lengths[i] for g in groups for i in g)
            for n, g in enumerate(groups):
                name = f"{utts[g[0]][0]}_{len(g)}"
                x = np.concatenate([audio[i] for i in g])
                ends = np.cumsum([len(audio[i]) for i in g])
                for kind in SETS:
                    y, kept = (x, [(0, len(x))]) if kind == "natural" else shorten_pauses(x)
                    joins = [sum(max(0, min(b, e) - a) for a, b in kept) for e in ends]
                    np.save(OUT / f"{name}_{kind}.npy", (y * 32767).round().astype(np.int16))
                    items.append({"id": f"{name}_{kind}", "speaker": spk, "set": kind, "utterances": len(g),
                                  "seconds": len(y) / SR,
                                  "utterance_ends": [int(e) for e in joins], "ref": " ".join(utts[i][1] for i in g)})
    (OUT / "recordings.json").write_text(json.dumps(items, indent=1))
    for kind in SETS:
        s = np.array([x["seconds"] for x in items if x["set"] == kind])
        print(f"{kind}: {len(s)} recordings, {s.sum() / 60:.1f} min, length min/median/max "
              f"{s.min():.1f}/{np.median(s):.1f}/{s.max():.1f} s")
    print(f"left out: {dropped / 60:.1f} min (ends of chapters shorter than 30 s)")


# -- methods ---------------------------------------------------------------------
@dataclass(frozen=True)
class Piece:
    """audio[start:end] goes to the encoder; the tokens of audio[begin:stop] are used."""
    start: int
    end: int
    begin: int
    stop: int
    kind: str  # how it ended: "pause", "hard" (cut at the length limit) or "end" (of the recording)
    emitted: int  # samples recorded when it was sent


@dataclass(frozen=True)
class Method:
    pause: int = ck.PAUSE_BLOCKS  # blocks of silence that end a piece ...
    soft: int = ck.SOFT_BLOCKS  # ... once it holds this many
    smooth: int = 1  # hard cut: the quietest stretch of this many blocks ...
    window: int = OLD_WINDOW  # ... in the last this many blocks
    gap: bool = False  # hard cut in the longest unvoiced stretch of the window, if there is one of `smooth` blocks
    quiet: float = 0.0  # with gap: a gap is what stays below this many times the quietest stretch, not
    floor: float = 0.0  # what counts as speech (3 times the noise floor); or below this many times the floor
    right: bool = False  # the encoder also hears what was recorded after a hard cut
    margin: int = 0  # with right: at least this many blocks of it
    left: int = 0  # the encoder also hears this many blocks before a hard cut again
    left_pause: int = 0  # the same before a cut at a pause
    carry: str = "none"  # decoder state and last token go on into the next piece: "none", "hard" or "all" cuts
    merge: int = 0  # pieces overlap by this many blocks at a hard cut, and their tokens are aligned
    warm: bool = False  # with left: decode the repeated audio too (fresh decoder) and drop its tokens
    align: bool = False  # with left and right: align the tokens of the overlap instead of splitting at the cut
    snap: bool = False  # with left: start at the quietest block within 0.5 s of there
    lead: int = 0  # blocks of silence before every piece but the first (its length limit shrinks with it)


P10 = Method(pause=10)
SMOOTH = Method(smooth=7)
BOTH = replace(SMOOTH, right=True, margin=17)
METHODS = {
    "old": Method(),
    "carry_hard": Method(carry="hard"),
    "carry_all": Method(carry="all"),
    # (a) cut points
    "pause_0.45": Method(pause=15),
    "pause_0.3": P10,
    "pause_0.2": Method(pause=7),
    "pause_0.3_soft4": Method(pause=10, soft=133),
    "smooth": SMOOTH,
    "smooth_w5": Method(smooth=7, window=166),
    "gap_w5": Method(smooth=4, window=166, gap=True),
    "pause_0.3_smooth_w5": Method(pause=10, smooth=7, window=166),
    # (b) overlap, tokens aligned
    "merge_1": Method(merge=33),
    "merge_2": Method(merge=67),
    # context for the encoder around a hard cut, tokens split at the cut
    "right": replace(SMOOTH, right=True),
    "right_margin": replace(SMOOTH, right=True, margin=17),
    "right_margin_carry": replace(SMOOTH, right=True, margin=17, carry="hard"),
    "left1_carry": replace(SMOOTH, left=33, carry="hard"),
    "both1": replace(SMOOTH, right=True, margin=17, left=33),
    "both1_carry": replace(SMOOTH, right=True, margin=17, left=33, carry="hard"),
    "both1_carry_all": replace(SMOOTH, right=True, margin=17, left=33, left_pause=33, carry="all"),
    "both2": replace(SMOOTH, right=True, margin=17, left=67),
    "both2_carry": replace(SMOOTH, right=True, margin=17, left=67, carry="hard"),
    "both1_carry_pause_0.3": replace(SMOOTH, pause=10, right=True, margin=17, left=33, carry="hard"),
    "both1_warm": replace(BOTH, left=33, warm=True),
    "both2_warm": replace(BOTH, left=67, warm=True),
    "both1_warm_snap": replace(BOTH, left=33, warm=True, snap=True),
    "both2_warm_snap": replace(BOTH, left=67, warm=True, snap=True),
    "both1_align": replace(BOTH, left=33, warm=True, align=True),
    "both1_align_snap": replace(BOTH, left=33, warm=True, align=True, snap=True),
    "both2_align_snap": replace(BOTH, left=67, warm=True, align=True, snap=True),
    "lead_0.3": Method(lead=10),
    "gap_w5_lead_0.3": Method(smooth=4, window=166, gap=True, lead=10),
    "both1_warm_snap_lead_0.3": replace(BOTH, left=33, warm=True, snap=True, lead=10),
    "gap_w4": Method(smooth=4, window=133, gap=True),
    "gap_w5_long": Method(smooth=1, window=166, gap=True),
    "gap_w6": Method(smooth=4, window=200, gap=True),
    "pause_0.3_gap_w5": Method(pause=10, smooth=4, window=166, gap=True),
    "pause_0.2_gap_w5": Method(pause=7, smooth=4, window=166, gap=True),
    "gap_quiet1.5": Method(smooth=4, window=166, gap=True, quiet=1.5),
    "gap_quiet2": Method(smooth=4, window=166, gap=True, quiet=2.0),
    "gap_quiet3": Method(smooth=4, window=166, gap=True, quiet=3.0),
    "gap_floor1.5": Method(smooth=4, window=166, gap=True, floor=1.5),
    "gap_floor2": Method(smooth=4, window=166, gap=True, floor=2.0),
    "smooth10_w5": Method(smooth=10, window=166),
    "smooth15_w5": Method(smooth=15, window=166),
    "smooth10_w6": Method(smooth=10, window=200),
}
SWEEP = ["old", "whole", "utterances", *(m for m in METHODS if m != "old")]


class Traced(ck.Chunker):
    """The app's Chunker, noting where its pieces lie in the recording."""

    def __init__(self):
        super().__init__()
        self.at, self.found = 0, []

    def _emit(self, k):
        n, start = len(self.blocks), self.at
        size = sum(len(b) for b in self.blocks[:k])
        kind = "pause" if n < ck.MAX_BLOCKS else "hard"
        if n >= ck.SOFT_BLOCKS and not any(self.speech[-ck.PAUSE_BLOCKS:]):
            kind = "pause"
        self.at += size
        out = super()._emit(k)
        if out:
            self.found.append(Piece(start, self.at, start, self.at, kind, self.total))
        return out


def app_pieces(audio):
    """The pieces of the app's own Chunker, fed as the microphone does."""
    c, n = Traced(), 0
    for i in range(0, len(audio), BLOCK):
        c.push(audio[i:i + BLOCK])
    n = len(c.found)
    c.finish()
    return [replace(p, kind="end") if i >= n else p for i, p in enumerate(c.found)]


class Planner(ck.Chunker):
    """A Chunker with the choices of a Method. The levels, the noise floor and what counts
    as speech are the app's; only where it cuts and what it sends differ."""

    def __init__(self, m):
        super().__init__()
        self.m, self.at, self.found = m, 0, []
        self.ctx = 0  # blocks before self.at that the next piece starts with
        self.lead = 0  # blocks of silence before it
        self.deciding = False

    def _emit(self, k, kind="end"):
        if not self.deciding:  # the app's own decision
            return []
        m, n = self.m, len(self.blocks)
        size = sum(len(b) for b in self.blocks[:k])
        voiced, levels = sum(self.speech[:k]), self.levels[:k]
        start, cut = self.at - self.ctx * BLOCK, self.at + size
        end = self.at + sum(len(b) for b in self.blocks) if (kind == "hard" and (m.right or m.merge)) else cut
        begin = self.at
        self.blocks, self.levels, self.speech = self.blocks[k:], self.levels[k:], self.speech[k:]
        self.at = cut
        # context only from audio that this piece held too
        ctx = {"hard": m.left, "pause": m.left_pause}.get(kind, 0)
        self.ctx = min(ctx, (cut - start) // BLOCK)
        if m.snap and self.ctx and k > self.ctx + 17:
            near = levels[k - self.ctx - 17:k - self.ctx + 17]
            self.ctx += 17 - int(np.argmin(near)) - 1
        self.lead = m.lead
        if n and voiced >= (1 if self.heard else ck.MIN_VOICED):
            self.heard = True
            self.found.append(Piece(start, end, begin, cut, kind, self.total))
        return []

    def _block(self, b):
        super()._block(b)
        m, n, self.deciding = self.m, len(self.blocks), True
        if n >= m.soft and not any(self.speech[-m.pause:]):
            self._emit(n - m.pause // 2, "pause")
        elif n + self.ctx + self.lead >= ck.MAX_BLOCKS:
            self._emit(n - m.merge if m.merge else self._hard(n), "hard")
        self.deciding = False
        return []

    def _hard(self, n):
        """Blocks before the best cut: after the middle of the quietest stretch near the end."""
        m = self.m
        hi = n - m.margin  # the cut lies in blocks lo..hi
        lo = max(1, n - m.window)
        if m.gap:
            speech = self.speech
            if m.quiet or m.floor:
                level = np.array(self.levels)
                power = np.convolve(np.square(level[lo:hi]), np.ones(m.smooth) / m.smooth, "valid")
                limit = m.quiet * np.sqrt(power.min()) if m.quiet else m.floor * self.noise
                speech = level > limit
            best, i = (0, 0), lo
            while i < hi:
                j = i
                while j < hi and not speech[j]:
                    j += 1
                best = max(best, (j - i, i))
                i = j + 1
            if best[0] >= m.smooth:
                return best[1] + (best[0] + 1) // 2
        w = m.smooth
        power = np.square(self.levels[lo:hi])
        mean = np.convolve(power, np.ones(w) / w, "valid")  # over blocks i..i+w-1
        return lo + int(np.argmin(mean)) + (w + 1) // 2

    def finish(self):
        self.deciding = True
        super().finish()
        return []


def pieces_of(name, audio, ends=()):
    if name == "utterances":  # as LibriSpeech was cut, in the pauses between the sentences
        return [Piece(a, b, a, b, "pause", b) for a, b in zip([0, *ends[:-1]], ends)]
    if name == "whole":
        return [Piece(0, len(audio), 0, len(audio), "end", len(audio))]
    if name == "app":
        return app_pieces(audio)
    p = Planner(METHODS[name])
    for i in range(0, len(audio), BLOCK):
        p.push(audio[i:i + BLOCK])
    p.finish()
    return p.found


# -- transcription ---------------------------------------------------------------
class Recognizer:
    def __init__(self, threads=None):
        import parakeet_pipeline as pp

        self.model = pp.Parakeet("encoder-model.onnx", threads=threads)
        self.dec = self.model.dec if hasattr(self.model, "dec") else self.model.joint.sess  # after experiment 016
        shapes = {x.name: x.shape for x in self.dec.get_inputs()}
        self.state_shape = (shapes["input_states_1"][0], 1, shapes["input_states_1"][2])
        self.cache = {}

    def new_recording(self, audio):
        self.audio, self.cache = audio, {}

    def frames(self, start, end, whole=False, lead=0):
        """Encoder output [T, 1024] of audio[start:end] plus the app's padding, and its time."""
        key = (start, end, lead)
        if key not in self.cache:
            pad = ck.PAD if whole else max(0, min(ck.PAD, ck.LIMIT - (end - start) - lead))
            x = np.concatenate([np.zeros(lead, np.float32), self.audio[start:end], np.zeros(pad, np.float32)])
            assert whole or len(x) <= PROGRAM, len(x) / SR
            t = time.perf_counter()
            enc, n = self.model.encode(*self.model.features(x))
            self.cache[key] = enc[0, :, :int(n[0])].T, time.perf_counter() - t
        return self.cache[key]

    def decode(self, frames, t=0, stop=None, state=None):
        """The greedy TDT loop of Parakeet.decode over frames[t:stop], from a given
        state (LSTM states, last token). Returns [(token, frame)], state, next frame."""
        m = self.model
        s1, s2, last = state or (np.zeros(self.state_shape, np.float32), np.zeros(self.state_shape, np.float32), m.blank)
        n = len(frames) if stop is None else min(stop, len(frames))
        out, emitted = [], 0
        while t < n:
            y, n1, n2 = self.dec.run(["outputs", "output_states_1", "output_states_2"], {
                "encoder_outputs": frames[t][None, :, None], "targets": np.array([[last]], np.int32),
                "target_length": np.array([1], np.int32), "input_states_1": s1, "input_states_2": s2})
            y = np.squeeze(y)
            token, step = int(y[:m.vocab_size].argmax()), int(y[m.vocab_size:].argmax())
            if token != m.blank:
                s1, s2, last = n1, n2, token
                out.append((token, t))
                emitted += 1
            if step > 0:
                t, emitted = t + step, 0
            elif token == m.blank or emitted == 10:
                t, emitted = t + 1, 0
        return out, (s1, s2, last), t

    def transcribe(self, name, pieces):
        """Pieces -> [(token, sample)] per stretch of text, and seconds of work per piece. A
        piece whose decoder went on from the piece before belongs to the same stretch."""
        m = METHODS.get(name, Method())
        parts, work, state, over = [], [], None, 0
        for i, p in enumerate(pieces):
            lead = m.lead * BLOCK if i else 0
            frames, enc_s = self.frames(p.start, p.end, whole=name in ("whole", "utterances"), lead=lead)
            t0 = time.perf_counter()
            before = pieces[i - 1].kind if i else None
            joined = i > 0 and pieces[i - 1].stop == p.begin and m.carry in ("all", before)
            origin = p.start - lead
            cut = round((p.begin - origin) / FRAME)
            first = 0 if m.warm else cut
            # The decoder may have stepped past the cut: it goes on where it stopped.
            first += over if joined else 0
            open_end = p.kind != "hard" or p.end == p.stop  # to the end, padding included
            stop = None if open_end or m.merge or m.align else round((p.stop - origin) / FRAME)
            tokens, state, t = self.decode(frames, first, stop, state if joined else None)
            over = max(0, t - stop) if stop is not None else 0
            if m.warm and not m.align:
                tokens = [(k, f) for k, f in tokens if f >= cut]
            tokens = [(k, origin + f * FRAME) for k, f in tokens]
            work.append(enc_s + time.perf_counter() - t0)
            if (m.merge or m.align) and before == "hard":
                parts[-1], tokens = align(parts[-1], tokens, p.start, pieces[i - 1].end)
                joined = True
            if joined:
                parts[-1] = parts[-1] + tokens
            else:
                parts.append(tokens)
        return parts, work

    def words(self, parts):
        """[(word, sample)] of the text the app would insert: the stretches with a space between."""
        import parakeet_pipeline as pp

        out = []
        for tokens in parts:
            text = "".join(self.model.vocab[k] for k, _ in tokens)
            times = [at for k, at in tokens for _ in self.model.vocab[k]]
            for x in reversed([x for x in pp._SPACE.finditer(text) if not x.group(1)]):  # as Parakeet.decode does
                text, times = text[:x.start()] + text[x.end():], times[:x.start()] + times[x.end():]
            out += [(w.group(), times[w.start()]) for w in re.finditer(r"\S+", text)]
        return out


def align(a, b, lo, hi, slack=int(0.4 * SR)):
    """Joins the tokens of two overlapping pieces: both heard lo..hi. The longest run of equal
    tokens at about the same time in both is where they meet, else the middle of the overlap."""
    ia = [i for i, (_, t) in enumerate(a) if t >= lo - slack]
    ib = [j for j, (_, t) in enumerate(b) if t <= hi + slack]
    best = (0, 0, 0)
    run = {}
    for i in ia:
        new = {}
        for j in ib:
            if a[i][0] == b[j][0] and abs(a[i][1] - b[j][1]) <= slack:
                new[j] = run.get(j - 1, 0) + 1
                best = max(best, (new[j], i, j))
        run = new
    if best[0] >= 2 or (best[0] == 1 and len(ia) <= 3):
        n, i, j = best
        back = n // 2
        return a[:i + 1 - back], b[j + 1 - back:]
    mid = (lo + hi) / 2
    return [x for x in a if x[1] < mid], [x for x in b if x[1] >= mid]


# -- scoring ---------------------------------------------------------------------
def alignment(ref, hyp):
    """Edit-distance alignment: [(i or None, j or None)], and the errors charged to each
    reference word (an insertion counts for the reference word before it)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[0], d[:, 0] = np.arange(m + 1), np.arange(n + 1)
    cols = np.arange(m + 1)
    codes = {}
    r = np.array([codes.setdefault(w, len(codes)) for w in ref], np.int64)
    h = np.array([codes.setdefault(w, len(codes)) for w in hyp], np.int64)
    for i in range(1, n + 1):
        row = np.minimum(d[i - 1, 1:] + 1, d[i - 1, :-1] + (h != r[i - 1]))
        full = np.concatenate([[i], row])
        d[i] = np.minimum.accumulate(full - cols) + cols  # insertions
    i, j, pairs = n, m, []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and d[i, j] == d[i - 1, j] + 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    pairs.reverse()
    errors, last = np.zeros(max(n, 1), int), 0
    for i, j in pairs:
        if i is not None:
            last = i
            errors[i] += j is None or ref[i] != hyp[j]
        else:
            errors[last] += 1
    assert errors.sum() == d[n, m]
    return pairs, errors


def skips(pairs, least=5):
    """How often at least this many reference words in a row are missing."""
    n = run = 0
    for i, j in pairs:
        run = run + 1 if j is None else 0
        n += run == least
    return n


def norm_words(timed):
    """Timed words -> normalized words with their times (one word may become several)."""
    import parakeet_pipeline as pp

    return [(w, at) for word, at in timed for w in pp.normalize(word)]


def ref_times(ref, timed):
    """A time for each reference word, from a transcript with times."""
    pairs, _ = alignment(ref, [w for w, _ in timed])
    known = [(i, timed[j][1]) for i, j in pairs if i is not None and j is not None]
    if not known:
        return np.zeros(len(ref))
    return np.interp(np.arange(len(ref)), [i for i, _ in known], [t for _, t in known])


def run(which, names, shard, limit=None, threads=None):
    items = json.loads((OUT / "recordings.json").read_text())
    k, n = map(int, shard.split("/"))
    mine = speakers(which, items)[k::n]
    items = [x for x in items if x["speaker"] in mine][:limit]
    items += [{**x, "id": x["id"] + "_noisy", "set": "noisy"} for x in items if x["set"] == "tight"]
    print(f"speakers {mine}: {len(items)} recordings, {sum(x['seconds'] for x in items) / 60:.1f} min", flush=True)
    import parakeet_pipeline as pp

    rec, results, t0 = Recognizer(threads), [], time.perf_counter()
    for x in items:
        audio = np.load(OUT / f"{x['id'].removesuffix('_noisy')}.npy").astype(np.float32) / 32768
        if x["set"] == "noisy":
            audio = add_noise(audio)
        rec.new_recording(audio)
        ref = pp.normalize(x["ref"])
        # Times of the reference words, and the text to compare punctuation and capitals with
        # (LibriSpeech has none): the original utterances, the method that skips the least.
        clean = rec.words(rec.transcribe("utterances", pieces_of("utterances", audio, x["utterance_ends"]))[0])
        at = ref_times(ref, norm_words(clean))
        base = pieces_of("old", audio)
        cuts = [p.stop for p in base if p.kind == "hard"]
        regions = {  # the same reference words for every method
            "hard": np.array([any(p.begin <= t < p.stop for p in base if p.kind == "hard") for t in at], bool),
            "near": np.array([any(abs(t - c) <= NEAR_S * SR for c in cuts) for t in at], bool)}
        row = {**{key: x[key] for key in ("id", "speaker", "set", "seconds")}, "words": len(ref),
               "region_words": {r: int(v.sum()) for r, v in regions.items()}, "methods": {}}
        text_of = {}
        for name in names:
            pieces = pieces_of(name, audio, x["utterance_ends"])
            parts, work = rec.transcribe(name, pieces)
            timed = rec.words(parts)
            pairs, errors = alignment(ref, [w for w, _ in norm_words(timed)])
            if name in ("old", "app", "utterances") and skips(pairs):
                missing = [i for i, j in pairs if j is None and i is not None]
                print(f"   {name} {x['id']} skipped", [f"{at[i] / SR:.1f}:{ref[i]}" for i in missing],
                      [(round(p.begin / SR, 2), p.kind) for p in pieces])
            fmt = alignment([w for w, _ in clean], [w for w, _ in timed])[1].sum()
            row["methods"][name] = {
                "errors": int(errors.sum()), **{r: int(errors[v].sum()) for r, v in regions.items()},
                "skips": skips(pairs), "format": int(fmt), "text_words": len(clean), "pieces": len(pieces),
                "hard_cuts": sum(p.kind == "hard" for p in pieces),
                "encoded_s": round(sum(p.end - p.start for p in pieces) / SR, 2),
                "work_s": [round(w, 3) for w in work], "last_s": round((pieces[-1].end - pieces[-1].start) / SR, 2)
                if pieces else 0.0,
                "sent": [round(p.emitted / SR, 2) for p in pieces],
                "text": " ".join(w for w, _ in timed)}
            text_of[name] = [(p, " ".join(w for w, at in timed if p.begin <= at < p.stop)) for p in pieces]
        for name in names:  # what went wrong where a method loses much more than the app
            if row["methods"][name]["errors"] > row["methods"][names[0]]["errors"] + 7:
                for p, text in text_of[name]:
                    print(f"   {name} {x['id']} [{p.start / SR:.2f} {p.begin / SR:.2f} {p.stop / SR:.2f} "
                          f"{p.end / SR:.2f} {p.kind}] {text}")
        results.append(row)
        print(f"{time.perf_counter() - t0:6.0f} s {x['id']} {x['seconds']:.0f} s, errors "
              + " ".join(f"{a}={b['errors']}" for a, b in row["methods"].items()), flush=True)
    (OUT / "results").mkdir(exist_ok=True)
    (OUT / "results" / f"{which}_{k}.json").write_text(json.dumps(results))


# -- report ----------------------------------------------------------------------
def bootstrap(rows, name, base, field="errors", words=None, n=4000):
    """95% interval of WER(name) - WER(base) in points, resampling speakers."""
    words = words or (lambda r: r["words"])
    spk = sorted({r["speaker"] for r in rows})
    diff = np.array([sum(r["methods"][name][field] - r["methods"][base][field] for r in rows if r["speaker"] == s)
                     for s in spk], float)
    size = np.array([sum(words(r) for r in rows if r["speaker"] == s) for s in spk], float)
    pick = np.random.default_rng(0).integers(0, len(spk), (n, len(spk)))
    d = 100 * diff[pick].sum(1) / np.maximum(size[pick].sum(1), 1)
    return [round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])]


def report(which, base="old"):
    rows = [r for p in sorted((OUT / "results").glob(f"{which}_*.json")) for r in json.loads(p.read_text())]
    names = list(rows[0]["methods"])
    summary = {"speakers": len({r["speaker"] for r in rows}), "sets": {}}
    for label in (*SETS, "both", "noisy"):
        sub = [r for r in rows if r["set"] == label or (label == "both" and r["set"] in SETS)]
        if not sub:
            continue
        words = sum(r["words"] for r in sub)
        minutes = sum(r["seconds"] for r in sub) / 60
        rw = {k: sum(r["region_words"][k] for r in sub) for k in ("hard", "near")}
        out = {"recordings": len(sub), "minutes": round(minutes, 1), "words": words, "region_words": rw, "methods": {}}
        print(f"\n{label}: {len(sub)} recordings, {minutes:.1f} min, {words} words; {rw['hard']} in the old "
              f"rule's hard-cut pieces, {rw['near']} within {NEAR_S} s of its hard cuts")
        print(f"{'method':24s}  WER   vs old [95%]          hard   near  skips  format  pieces/min hard/min enc s/min "
              "piece ms (cloud CPU)")
        for name in names:
            m = [r["methods"][name] for r in sub]
            tot = {k: sum(x[k] for x in m) for k in ("errors", "hard", "near", "skips", "format", "text_words", "pieces",
                                                     "hard_cuts", "encoded_s")}
            work = [w for x in m for w in x["work_s"]]
            res = {"wer": round(100 * tot["errors"] / words, 3), "errors": tot["errors"],
                   "vs_old": round(100 * (tot["errors"] - sum(r["methods"][base]["errors"] for r in sub)) / words, 3),
                   "vs_old_95": bootstrap(sub, name, base),
                   "hard_wer": round(100 * tot["hard"] / max(rw["hard"], 1), 3),
                   "near_wer": round(100 * tot["near"] / max(rw["near"], 1), 3),
                   "skips": tot["skips"],
                   "format_diff": round(100 * tot["format"] / tot["text_words"], 3),
                   "pieces_per_min": round(tot["pieces"] / minutes, 2),
                   "hard_cuts_per_min": round(tot["hard_cuts"] / minutes, 2),
                   "encoded_s_per_min": round(tot["encoded_s"] / minutes, 1),
                   "piece_ms_median_cloud_cpu": round(1000 * float(np.median(work))),
                   "last_piece_ms_median_cloud_cpu": round(1000 * float(np.median([x["work_s"][-1] for x in m])))}
            out["methods"][name] = res
            print(f"{name:24s} {res['wer']:5.2f}  {res['vs_old']:+5.2f} [{res['vs_old_95'][0]:+.2f}, "
                  f"{res['vs_old_95'][1]:+.2f}]  {res['hard_wer']:5.2f}  {res['near_wer']:5.2f}  "
                  f"{res['skips']:4d}  {res['format_diff']:6.2f}  {res['pieces_per_min']:6.2f}  {res['hard_cuts_per_min']:6.2f}  "
                  f"{res['encoded_s_per_min']:6.1f}  {res['piece_ms_median_cloud_cpu']:5d}")
        summary["sets"][label] = out
    summary["machine"] = os.environ.get("MACHINE", "")
    path = ROOT / "experiments" / f"017_results_{which}.json"
    path.write_text(compact(summary) + "\n")
    return rows, summary


def compact(x, depth=0):
    """JSON with one line per method."""
    if not isinstance(x, dict) or depth == 4:
        return json.dumps(x)
    pad = " " * (depth + 1)
    return "{\n" + ",\n".join(f"{pad}{json.dumps(k)}: {compact(v, depth + 1)}" for k, v in x.items()) + "\n" + pad[1:] + "}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "run", "report"))
    ap.add_argument("--speakers", choices=("tune", "eval"), default="tune")
    ap.add_argument("--methods", default="sweep", help='"sweep" or names separated by commas')
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.command == "prepare":
        return prepare()
    if a.command == "report":
        report(a.speakers)
        return
    names = SWEEP if a.methods == "sweep" else a.methods.split(",")
    run(a.speakers, names, a.shard, a.limit, a.threads)


if __name__ == "__main__":
    main()

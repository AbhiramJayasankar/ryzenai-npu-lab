"""Cuts a dictation into pieces of at most 10 s for the 1-block NPU program.

Pieces are sent to the engine while you are still speaking, so only the last
piece is left to transcribe when the recording stops. A piece ends at a pause
(>= 0.6 s of silence once it holds 6 s of audio), or, at 10 s, in the middle of
the longest gap between words in its last 5 s (experiment 017). A recording
without speech yields nothing; once speech was heard, even a short last piece is
kept (it may end a cut word).
"""

from collections import deque

import numpy as np

SR = 16000
BLOCK = 480  # 30 ms
SOFT_BLOCKS = int(6.0 * SR / BLOCK)
MAX_BLOCKS = int(10.0 * SR / BLOCK)
CUT_BLOCKS = int(5.0 * SR / BLOCK)  # a piece that reaches 10 s is cut in this last part of it
GAP_BLOCKS = 4  # 0.12 s without speech: a gap between words, not inside one
PAUSE_BLOCKS = 20  # 0.6 s
MIN_VOICED = 6  # 0.18 s of speech
MIN_RMS = 0.004
ADAPT_BLOCKS = 100  # 3 s: a level this steady is background, not speech
PAD = int(0.3 * SR)  # silence appended to every piece
LIMIT = int(10.2 * SR)  # the 1-block NPU program holds 10.24 s


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


class Chunker:
    def __init__(self):
        self.blocks, self.levels, self.speech = [], [], []
        self.noise = None
        self.recent = deque(maxlen=ADAPT_BLOCKS)  # levels of the last 3 s
        self.heard = False  # a piece with speech has been emitted
        self.level = 0.0
        self.pending = np.zeros(0, np.float32)
        self.total = 0

    def push(self, audio):
        """Add captured samples (any length); returns finished pieces."""
        self.total += len(audio)
        data = np.concatenate([self.pending, audio]) if len(self.pending) else audio
        n = len(data) // BLOCK * BLOCK
        self.pending = data[n:].copy()
        out = []
        for i in range(0, n, BLOCK):
            out += self._block(data[i:i + BLOCK])
        return out

    def finish(self):
        if len(self.pending):
            r = rms(self.pending)
            self.blocks.append(self.pending)
            self.levels.append(r)
            self.speech.append(self.noise is not None and self._voiced(r))
            self.pending = np.zeros(0, np.float32)
        return self._emit(len(self.blocks))

    def _voiced(self, r):
        return r > max(3.0 * self.noise, MIN_RMS)

    def _block(self, b):
        r = self.level = rms(b)
        if self.noise is None:
            # Start low: speech (or the start sound) in the first block must not
            # become the noise floor, and quiet speech must count from the start.
            # A noisier room raises it below.
            self.noise = min(r, MIN_RMS / 3)
        voiced = self._voiced(r)
        if r < self.noise:
            self.noise = 0.7 * self.noise + 0.3 * r
        elif not voiced:
            self.noise = 0.98 * self.noise + 0.02 * r
        self.recent.append(r)
        if len(self.recent) == ADAPT_BLOCKS and min(self.recent) > 3.0 * self.noise:
            # Even the quietest 30 ms of the last 3 s counts as speech, which real
            # speech (with its gaps between syllables) never does: it is steady
            # background (a fan, hum), so that is the noise floor.
            self.noise = min(self.recent)
        self.blocks.append(b)
        self.levels.append(r)
        self.speech.append(voiced)
        n = len(self.blocks)
        if n >= SOFT_BLOCKS and not any(self.speech[-PAUSE_BLOCKS:]):
            return self._emit(n - PAUSE_BLOCKS // 2)
        if n >= MAX_BLOCKS:
            return self._emit(self._cut())
        return []

    def _cut(self):
        """Where to cut without a pause: how many blocks the piece keeps. A piece that starts
        inside a word or right after one can make Parakeet skip to the next sentence, so the
        cut goes into the middle of the longest gap, not to the quietest single block."""
        first = len(self.blocks) - CUT_BLOCKS
        longest = start = run = 0
        for i, voiced in enumerate(self.speech[first:]):
            run = 0 if voiced else run + 1
            if run >= max(longest, GAP_BLOCKS):  # of equal gaps the last
                longest, start = run, i + 1 - run
        if not longest:  # no gap (fast speech, a noisy room): the quietest stretch of that length
            power = np.convolve(np.square(self.levels[first:]), np.ones(GAP_BLOCKS), "valid")
            longest, start = GAP_BLOCKS, int(np.argmin(power))
        return first + start + (longest + 1) // 2

    def _emit(self, k):
        piece, voiced = self.blocks[:k], sum(self.speech[:k])
        self.blocks, self.levels, self.speech = self.blocks[k:], self.levels[k:], self.speech[k:]
        if not piece or voiced < (1 if self.heard else MIN_VOICED):
            return []
        self.heard = True
        audio = np.concatenate(piece)
        # Trailing silence: without it Parakeet tends to invent an ending for a
        # sentence cut mid-word ("... suggested that the menu was a very good idea").
        pad = max(0, min(PAD, LIMIT - len(audio)))
        return [np.concatenate([audio, np.zeros(pad, np.float32)])]

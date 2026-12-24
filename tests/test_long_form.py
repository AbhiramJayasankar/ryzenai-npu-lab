"""CPU-only checks of experiment 017's piece planning, token joining and scoring (no model)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_chunker import noise, silence, speech

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("long_form", ROOT / "experiments" / "017_long_form.py")
lf = importlib.util.module_from_spec(spec)
sys.modules["long_form"] = lf  # dataclasses look the module up
spec.loader.exec_module(lf)
SR, BLOCK = lf.SR, lf.BLOCK


def dictation():
    return np.concatenate([noise(10 * BLOCK, 0.0005), speech(8 * SR), silence(SR), speech(27 * SR),
                           silence(SR // 3), speech(4 * SR), silence(SR), speech(2 * SR + 123)])


def test_default_method_cuts_where_the_app_does(monkeypatch):
    monkeypatch.setitem(lf.METHODS, "default", lf.Method())
    audio = dictation()
    assert lf.pieces_of("default", audio) == lf.app_pieces(audio)
    assert {p.kind for p in lf.app_pieces(audio)} == {"pause", "hard", "end"}


@pytest.mark.parametrize("name", lf.METHODS)
def test_pieces_fit_the_npu_and_cover_the_recording(name):
    audio = dictation()
    pieces = lf.pieces_of(name, audio)
    assert pieces[0].begin == 0 and pieces[-1].stop == len(audio)
    for p in pieces:
        assert 0 <= p.start <= p.begin < p.stop <= p.end <= len(audio)
        assert p.end - p.start <= 10 * SR  # leaves room for 0.2 s of padding
        assert p.end <= p.emitted  # nothing is sent before it was recorded
    for a, b in zip(pieces, pieces[1:]):
        assert a.stop == b.begin  # no gap, nothing twice


def test_shortened_pauses():
    audio = np.concatenate([speech(2 * SR), silence(SR), speech(2 * SR)])
    out, kept = lf.shorten_pauses(audio)
    assert sum(b - a for a, b in kept) == len(out)
    assert abs(len(out) - 4.2 * SR) <= 0.05 * SR
    np.testing.assert_array_equal(out[:2 * SR - 5000], audio[:2 * SR - 5000])
    np.testing.assert_array_equal(out[-2 * SR + 5000:], audio[-2 * SR + 5000:])


def test_groups_are_consecutive_and_in_range():
    lengths = [12, 9, 20, 5, 31, 14, 8, 33, 2, 7]
    groups = lf.group(lengths, (30, 60, 90))
    assert [i for g in groups for i in g] == sorted(i for g in groups for i in g)
    assert all(30 <= sum(lengths[i] for i in g) <= 90 for g in groups)


def test_errors_are_charged_to_reference_words():
    ref = "the cat sat on the mat".split()
    assert lf.alignment(ref, "the cat sat down on the hat".split())[1].tolist() == [0, 0, 1, 0, 0, 1]
    assert lf.alignment(ref, "cat sat on mat".split())[1].tolist() == [1, 0, 0, 0, 1, 0]
    assert lf.alignment(ref, [])[1].tolist() == [1] * 6
    assert lf.alignment([], ["a"])[1].tolist() == [1]


def test_skipped_stretches():
    ref = list("abcdefghijklm")
    assert lf.skips(lf.alignment(ref, list("abcijklm"))[0]) == 1  # five in a row
    assert lf.skips(lf.alignment(ref, list("abcdijklm"))[0]) == 0  # four


def test_overlapping_tokens_are_joined_once():
    a = [(k, 1000 * k) for k in range(100, 110)] + [(7, 110000)]  # the cut-off end is misheard
    b = [(8, 103100)] + [(k, 1000 * k + 200) for k in range(105, 120)]
    left, right = lf.align(a, b, 103000, 111000)
    assert [k for k, _ in left + right] == list(range(100, 120))


def test_overlap_without_common_tokens_is_split_in_the_middle():
    a, b = [(1, 0), (2, 90000), (3, 110000)], [(4, 91000), (5, 109000)]
    assert lf.align(a, b, 80000, 120000) == ([(1, 0), (2, 90000)], [(5, 109000)])


class FakeDecoder:
    """Emits the frame's own number as a token, and skips ahead by the frame's step."""

    def run(self, names, feeds):
        x = feeds["encoder_outputs"][0, :, 0]
        out = np.zeros(200 + 5, np.float32)
        out[int(x[0])] = 1
        out[200 + int(x[1])] = 1
        return out, feeds["input_states_1"] + 1, feeds["input_states_2"]


def test_decoding_in_parts_with_the_state_equals_decoding_at_once():
    class Model:
        state_shape, blank, vocab_size, dec = (2, 1, 4), 199, 200, FakeDecoder()

    rec = object.__new__(lf.Recognizer)
    rec.model = Model()
    rng = np.random.default_rng(1)
    frames = np.stack([np.where(rng.random(90) < 0.5, 199, np.arange(90)), rng.integers(1, 5, 90)], 1)
    want, state, end = rec.decode(frames)
    first, s, t = rec.decode(frames, 0, 40)
    assert t >= 40
    rest, s, last = rec.decode(frames, t, None, s)
    assert first + rest == want and last == end and s[2] == state[2]
    np.testing.assert_array_equal(s[0], state[0])

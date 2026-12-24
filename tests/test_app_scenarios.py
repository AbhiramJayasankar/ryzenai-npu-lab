"""NPU Dictate from start to quit, with a fake engine, a WAV file as the microphone and a
tiny model bundle (Windows only; nothing runs on an NPU and nothing is downloaded from
the internet). Each scenario starts the app as its own process, sends it events through a
file, and checks what it wrote to app.log and engine.log. The hooks are listed in
apps/npu_dictate/README.md.

Quit a running NPU Dictate first: only one copy of the app can run at a time."""

import codecs
import hashlib
import importlib.util
import json
import os
import re
import site
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

WINDOWS = sys.platform == "win32"
pytestmark = pytest.mark.skipif(not WINDOWS, reason="NPU Dictate is a Windows app")

APP = Path(__file__).resolve().parents[1] / "apps" / "npu_dictate" / "npu_dictate.py"
SR = 16000
FILES = {"weights.bin": bytes(range(256)) * 12000, "vocab.txt": b"a 0\nb 1\n" * 50, "encoder.xclbin": b"fake" * 300}
SETTINGS = {"shortcut": "ctrl+alt+shift+f12", "sounds": False, "autostart_set": True}
OUTPUT = re.compile(r"output (\d+): '(.*)'$")


# -- the test environment ----------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def ready_to_run():
    """Skips (on GitHub: fails) when the app cannot run here."""
    stop = pytest.fail if os.environ.get("GITHUB_ACTIONS") else pytest.skip
    lacking = [m for m in ("tkinter", "PIL", "pystray", "sounddevice") if importlib.util.find_spec(m) is None]
    if lacking:
        stop(f"not installed: {', '.join(lacking)} (see apps/npu_dictate/requirements.txt)")
    from apps.npu_dictate import engine, win32

    for name in ("Local\\NPU-Dictate-single-instance", engine.MUTEX):
        if win32.mutex_exists(name):
            stop("NPU Dictate is running: quit it first")


def speech(path, seconds):
    """A tone in bursts with short gaps: speech as far as chunker.py is concerned."""
    t = np.arange(int(seconds * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * 220 * t) * (t % 0.3 < 0.2)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((x * 32767).astype("<i2").tobytes())


def write_files(folder, files=FILES):
    """The tiny bundle: the files and their manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    write_manifest(folder / "manifest.json")


def write_manifest(path):
    path.write_text(json.dumps({"version": 1, "files": {
        n: {"bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in FILES.items()}}), encoding="utf-8")


class App:
    """The app as a subprocess. Events go in through a file, app.log and engine.log come out."""

    def __init__(self, tmp, settings=SETTINGS, args=("--background",), bundle=True, engine="0", speech_s=4.0,
                 **hooks):
        self.data = tmp / "appdata" / "NPU Dictate"
        self.data.mkdir(parents=True)
        raw = settings if isinstance(settings, bytes) else json.dumps(settings).encode()
        (self.data / "settings.json").write_bytes(raw)
        self.bundle = tmp / "bundle"
        if bundle:
            write_files(self.bundle)
        write_manifest(tmp / "app-manifest.json")
        speech(tmp / "speech.wav", speech_s)
        self.events = tmp / "events.txt"
        env = {k: v for k, v in os.environ.items() if not k.startswith("NPU_DICTATE_")}
        env.update(APPDATA=str(tmp / "appdata"), LOCALAPPDATA=str(tmp / "localappdata"), NO_PROXY="127.0.0.1",
                   PYTHONUSERBASE=site.getuserbase(),  # packages installed with --user are found through APPDATA
                   NPU_DICTATE_FAKE_ENGINE=engine, NPU_DICTATE_FAKE_MIC=str(tmp / "speech.wav"),
                   NPU_DICTATE_TEST_OUTPUT="1", NPU_DICTATE_TEST_EVENTS=f"@{self.events}",
                   NPU_DICTATE_TEST_QUIT_AFTER="60",  # only if the scenario itself did not get that far
                   NPU_DICTATE_BUNDLE=str(self.bundle), NPU_DICTATE_TEST_MANIFEST=str(tmp / "app-manifest.json"),
                   NPU_DICTATE_TEST_RELEASE="http://127.0.0.1:9/")  # nothing listens there
        env.update({f"NPU_DICTATE_{k}": str(v) for k, v in hooks.items()})
        self.console = tmp / "console.txt"
        with open(self.console, "wb") as out:
            self.proc = subprocess.Popen([sys.executable, str(APP), *args], env=env, cwd=tmp, stdout=out, stderr=out)

    # what the app wrote
    def read(self, name):
        p = self.data / name
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def log(self):
        """[(time, message)] of app.log."""
        found = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$", self.read("app.log"), re.M)
        return [(datetime.fromisoformat(t).timestamp(), msg) for t, msg in found]

    def times(self, text):
        return [t for t, msg in self.log() if text in msg]

    def states(self):
        return [msg.removeprefix("state: ") for _, msg in self.log() if msg.startswith("state: ")]

    def outputs(self):
        """{dictation number: text}, in the order they were inserted."""
        return {int(m[1]): m[2] for _, msg in self.log() if (m := OUTPUT.match(msg))}

    def fail(self, why):
        logs = "\n".join(f"--- {n} ---\n{self.read(n)}" for n in ("app.log", "engine.log", "fault.log"))
        pytest.fail(f"{why}\n{logs}\n--- console ---\n{self.console.read_text(errors='replace')}", pytrace=False)

    # driving it
    def wait(self, text, count=1, timeout=20.0):
        """Waits until app.log has `count` messages with this text."""
        end = time.monotonic() + timeout
        while len(self.times(text)) < count:
            if self.proc.poll() is not None:
                self.fail(f"the app exited (code {self.proc.returncode}) before {text!r} x{count}")
            if self.times("could not start"):  # it shows a dialog now
                self.fail("the app could not start")
            if time.monotonic() > end:
                self.fail(f"no {text!r} x{count} in app.log within {timeout:.0f} s")
            time.sleep(0.05)

    def send(self, *events):
        with open(self.events, "a", encoding="utf-8", newline="\n") as f:
            f.write("".join(e + "\n" for e in events))

    def dictate(self, number, seconds=1.2):
        """Press, speak, press, and wait for the text of dictation `number`."""
        before = self.states().count("recording")
        self.send("hotkey")
        self.wait("state: recording", before + 1)
        time.sleep(seconds)
        self.send("hotkey")
        self.wait(f"output {number}: ")

    def finish(self, timeout=20.0):
        """Waits for the app to exit by itself; it must have ended cleanly."""
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.fail(f"the app did not exit within {timeout:.0f} s")
        if code != 0 or not self.log() or self.log()[-1][1] != "app exit":
            self.fail(f"the app did not exit cleanly (code {code})")
        for name, bad in (("app.log", ("uncaught exception", "event error", "recorder error", "Traceback")),
                          ("engine.log", ("Traceback",)), ("fault.log", ("Fatal", "exception"))):
            if any(b in self.read(name) for b in bad):
                self.fail(f"an error in {name}")
        from apps.npu_dictate import engine, win32

        if win32.mutex_exists(engine.MUTEX):
            self.fail("an engine process is still alive after the app exited")

    def quit(self):
        self.send("quit")
        self.finish()

    def kill(self):
        if self.proc.poll() is None:  # with its engine (and the real python.exe behind a venv's)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True)
            self.proc.wait(10)


@pytest.fixture
def start(tmp_path):
    """start(...) runs the app; whatever is left of it at the end of the test is killed."""
    apps = []

    def run(**kw):
        apps.append(App(tmp_path, **kw))
        return apps[-1]

    yield run
    for app in apps:
        app.kill()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        s, name = self.server, self.path.lstrip("/")
        data = s.damaged.pop(name, FILES[name])  # damaged: sent once
        first = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        s.requests.append((name, first))
        s.gate.wait(20)
        self.send_response(206 if first else 200)
        self.send_header("Content-Length", str(len(data) - first))
        self.end_headers()
        body = data[first:]
        self.wfile.write(body[:s.cut.pop(name, len(body))])  # cut: the connection drops there, once

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.requests, srv.damaged, srv.cut, srv.gate = [], {}, {}, threading.Event()
    srv.gate.set()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}/"
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    yield srv
    srv.gate.set()
    srv.shutdown()
    srv.server_close()


def piece_seconds(text, index=0):
    """The length the fake engine reported for a one-piece dictation (it includes 0.3 s of padding)."""
    m = re.fullmatch(rf"piece {index} ([\d.]+) s ?", text)
    assert m, text
    return float(m[1])


# -- dictation -----------------------------------------------------------------------
def test_toggle(start):
    """Press, speak, press: with the timed events and the window open."""
    app = start(args=(), TEST_EVENTS="6:hotkey,8.5:hotkey", TEST_QUIT_AFTER=11)
    app.finish(40)
    assert app.states() == ["loading", "ready", "recording", "ready"]
    assert list(app.outputs()) == [1]
    assert 2.0 < piece_seconds(app.outputs()[1]) < 4.0
    assert app.outputs()[1].endswith(" s ")  # the trailing space
    assert len(app.times("spawned pid")) == 1
    assert "stop requested" in app.read("engine.log")


def test_long_dictation_is_cut_into_pieces(start):
    """The first piece is transcribed while the recording goes on; the text has them in order."""
    app = start(speech_s=20)
    app.wait("state: ready")
    app.dictate(1, seconds=11.5)
    app.quit()
    assert re.fullmatch(r"piece 0 [\d.]+ s piece 1 [\d.]+ s ", app.outputs()[1])
    engine = app.read("engine.log")
    assert engine.index("1.0 finished") < engine.index("1.1 started")


def test_hold_to_talk(start):
    app = start(settings={**SETTINGS, "mode": "hold"})
    app.wait("state: ready")
    app.send("hotkey")
    app.wait("state: recording")
    time.sleep(1.5)
    assert app.states()[-1] == "recording"  # as long as the shortcut is held
    app.send("release")
    app.wait("output 1: ")
    app.quit()
    assert app.states() == ["loading", "ready", "recording", "ready"]
    assert piece_seconds(app.outputs()[1]) > 1.5


def test_dictation_while_the_model_loads(start):
    app = start(engine="5")
    app.wait("spawned pid")
    app.dictate(1)
    app.quit()
    assert app.states() == ["loading", "recording", "loading", "ready"]
    piece_seconds(app.outputs()[1])
    engine = app.read("engine.log")
    assert engine.index("ready") < engine.index("1.0 started")


def test_dictation_while_an_earlier_engine_still_runs(start):
    """No engine process may start before the old one is gone: the pieces wait in the app."""
    from apps.npu_dictate import engine, win32

    old_engine = win32.create_mutex(engine.MUTEX)  # what a running engine process holds
    try:
        app = start()
        app.wait("state: loading")
        app.send("hotkey")
        app.wait("state: recording")
        time.sleep(1.2)
        app.send("hotkey")
        app.wait("state: loading", 2)
        time.sleep(1.5)
        assert not app.times("spawned pid")
    finally:
        win32.kernel32.CloseHandle(old_engine)
    app.wait("output 1: ")
    app.quit()
    piece_seconds(app.outputs()[1])


def test_two_dictations_back_to_back(start):
    """The second one starts at once, while the first is still being transcribed."""
    app = start(engine="0,2.5")
    app.wait("state: ready")
    app.send("hotkey")
    app.wait("state: recording")
    time.sleep(1.0)
    app.send("hotkey", "hotkey")
    app.wait("state: recording", 2)
    time.sleep(3.0)
    app.send("hotkey")
    app.wait("output 2: ")
    app.quit()
    assert list(app.outputs()) == [1, 2]
    first, second = (piece_seconds(app.outputs()[n]) for n in (1, 2))
    assert first < 2.5 < second  # each has its own audio


def test_unload_when_idle_and_reload_on_a_press(start):
    app = start(settings={**SETTINGS, "unload_after_s": 5})
    app.wait("state: unloaded")
    app.wait("exited with code 0 (closed by the app)")
    app.dictate(1)
    app.quit()
    assert app.states()[:3] == ["loading", "ready", "unloaded"]
    assert len(app.times("spawned pid")) == 2
    piece_seconds(app.outputs()[1])


# -- quitting ------------------------------------------------------------------------
@pytest.mark.parametrize("during", ["recording", "transcribing", "loading"])
def test_quit_during_a_dictation(start, during):
    """Nothing is inserted, the engine ends by itself (after the piece in progress), and so does the app."""
    app = start(engine="4" if during == "loading" else "0,3")
    app.wait("spawned pid" if during == "loading" else "state: ready")
    app.send("hotkey")
    app.wait("state: recording")
    time.sleep(1.0)
    if during == "transcribing":
        app.send("hotkey")
        end = time.monotonic() + 10
        while "1.0 started" not in app.read("engine.log") and time.monotonic() < end:
            time.sleep(0.05)
    app.quit()
    assert app.outputs() == {}
    engine = app.read("engine.log")
    assert "stop requested" in engine
    assert engine.count("started") == engine.count("finished") == (1 if during == "transcribing" else 0)


# -- engine failures -----------------------------------------------------------------
def test_start_failure_is_retried(start, tmp_path):
    """By itself after 10 s, then at once on a press. A dictation whose engine did not start is dropped."""
    flag = tmp_path / "no-memory"
    flag.touch()
    app = start(TEST_START_FAIL=flag)
    app.wait("start failed (retrying)", 2)
    failed, spawned = app.times("start failed"), app.times("spawned pid")
    assert 9 <= spawned[1] - failed[0] <= 14
    app.send("hotkey")  # the next retry by itself would be 30 s later
    app.wait("start failed (retrying)", 3, timeout=10)
    app.wait("state: waiting", 3)
    flag.unlink()
    app.dictate(2)
    app.quit()
    assert list(app.outputs()) == [2]
    assert len(app.times("spawned pid")) == 4


def test_engine_dies_before_npu_use(start, tmp_path):
    """Nothing reached the NPU, so it is started again (once by itself)."""
    flag = tmp_path / "die-once"
    flag.touch()
    app = start(TEST_DIE_ONCE=flag)
    app.wait("start failed (retrying): the engine process exited (code 3)")
    app.wait("state: ready")
    app.dictate(1)
    app.quit()
    assert not flag.exists()
    assert app.states()[:4] == ["loading", "waiting", "loading", "ready"]
    assert 9 <= app.times("spawned pid")[1] - app.times("start failed")[0] <= 14
    piece_seconds(app.outputs()[1])


def assert_stopped_for_good(app):
    """A press starts neither an engine nor a recording."""
    recordings = app.states().count("recording")
    app.send("hotkey")
    time.sleep(2.0)
    assert app.states()[-1] == "error"
    assert app.states().count("recording") == recordings
    assert len(app.times("spawned pid")) == 1


def test_engine_dies_after_npu_use(start):
    """That may be an NPU error: never started again."""
    app = start()
    app.wait("state: ready")
    os.kill(int(re.search(r"spawned pid (\d+)", app.read("app.log"))[1]), 9)
    app.wait("failed: The engine process exited")
    assert_stopped_for_good(app)
    app.quit()


def test_watchdog(start):
    """A piece takes longer than the watchdog allows: dictation stops for good, and the
    piece queued behind the slow one never starts, although the engine lives on."""
    app = start(engine="0,9", TEST_WATCHDOG=5)
    app.wait("state: ready")
    app.send("hotkey")
    app.wait("state: recording")
    time.sleep(0.8)
    app.send("hotkey", "hotkey")
    app.wait("state: recording", 2)
    time.sleep(0.8)
    app.send("hotkey")
    app.wait("state: ready", 3)
    app.wait("failed: The NPU did not answer within 5 s")
    assert_stopped_for_good(app)
    app.wait("exited with code 0 (closed by the app)")
    app.quit()
    engine = app.read("engine.log")
    assert engine.index("1.0 started") < engine.index("1.0 finished") < engine.index("stop requested")
    assert "2.0 started" not in engine
    assert app.outputs() == {}


def test_watchdog_hook_cannot_lengthen_the_watchdog():
    for hook, want in (("", "30.0"), ("99", "30.0"), ("5", "5.0")):
        out = subprocess.run([sys.executable, "-c", "import npu_dictate as n; print(n.WATCHDOG_S)"], cwd=APP.parent,
                             env={**os.environ, "NPU_DICTATE_TEST_WATCHDOG": hook}, capture_output=True, text=True)
        assert out.stdout.strip() == want, out.stderr


# -- the model files -----------------------------------------------------------------
def assert_bundle_complete(app):
    for name, data in FILES.items():
        assert (app.bundle / name).read_bytes() == data
    assert (app.bundle / "manifest.json").exists()  # written last: it marks the bundle complete
    assert not list(app.bundle.glob("*.part"))


def test_first_run_downloads_the_model(start, server):
    server.gate.clear()
    app = start(bundle=False, TEST_RELEASE=server.url)
    app.wait("state: download")
    app.send("hotkey")  # too early: no recording, and the download goes on
    time.sleep(1.0)
    server.gate.set()
    app.wait("model downloaded")
    app.wait("state: ready")
    app.dictate(1)
    app.quit()
    assert app.states() == ["download", "loading", "ready", "recording", "ready"]
    assert sorted(server.requests) == sorted((n, 0) for n in FILES)
    assert_bundle_complete(app)


def test_corrupt_download_is_fetched_again_on_a_press(start, server):
    bad = bytearray(FILES["vocab.txt"])
    bad[7] ^= 1
    server.damaged["vocab.txt"] = bytes(bad)
    app = start(bundle=False, TEST_RELEASE=server.url)
    app.wait("model download failed (press to retry): the downloaded vocab.txt does not match the manifest")
    app.wait("state: waiting")
    assert not (app.bundle / "vocab.txt").exists()
    assert not app.times("spawned pid")
    app.send("hotkey")
    app.wait("model downloaded")
    app.wait("state: ready")
    app.dictate(1)
    app.quit()
    assert sorted(server.requests) == sorted([("vocab.txt", 0)] + [(n, 0) for n in FILES])
    assert_bundle_complete(app)


def test_dropped_download_resumes_by_itself(start, server):
    server.cut["weights.bin"] = 100_000
    app = start(bundle=False, TEST_RELEASE=server.url)
    app.wait("model download failed: ")
    app.wait("model downloaded")
    app.wait("state: ready")
    app.quit()
    assert app.states() == ["download", "waiting", "download", "loading", "ready"]
    assert 9 <= app.times("model downloaded")[0] - app.times("model download failed")[0] <= 15
    assert [r for r in server.requests if r[0] == "weights.bin"] == [("weights.bin", 0), ("weights.bin", 100_000)]
    assert_bundle_complete(app)


def test_damaged_bundle_file_is_downloaded_again(start, server, tmp_path):
    """Same size, one bit wrong: only that file is fetched, before the engine starts."""
    bad = bytearray(FILES["encoder.xclbin"])
    bad[100] ^= 1
    write_files(tmp_path / "bundle", {**FILES, "encoder.xclbin": bytes(bad)})
    app = start(bundle=False, TEST_RELEASE=server.url)
    app.wait("state: ready")
    app.quit()
    assert app.states() == ["download", "loading", "ready"]
    assert server.requests == [("encoder.xclbin", 0)]
    assert_bundle_complete(app)


# -- settings.json -------------------------------------------------------------------
def test_settings_with_a_bom(start):
    """Notepad may save one. The settings still count: hold to talk, no trailing space."""
    app = start(settings=codecs.BOM_UTF8 + json.dumps({**SETTINGS, "mode": "hold", "trailing_space": False}).encode())
    app.wait("state: ready")
    app.send("hotkey")
    app.wait("state: recording")
    time.sleep(1.0)
    app.send("release")
    app.wait("output 1: ")
    app.quit()
    assert app.outputs()[1].endswith(" s")
    assert "settings.json unreadable" not in app.read("app.log")


BAD_SETTINGS = {
    "wrong types": json.dumps({"shortcut": 7, "mode": ["hold"], "microphone": None, "output": {"a": 1},
                               "trailing_space": "no", "sounds": 1, "overlay": None, "start_minimized": "yes",
                               "unload_after_s": "5", "autostart_set": True, "unknown": 1}).encode(),
    "unknown choices": json.dumps({"shortcut": "ctrl+nosuchkey", "mode": "toggel", "output": "print",
                                   "unload_after_s": -3, "autostart_set": True}).encode(),
    "not an object": b"[1, 2]",
    "cut off": b'{"mode": "ho',
}


@pytest.mark.parametrize("bad", BAD_SETTINGS)
def test_bad_settings_fall_back_to_the_defaults(start, bad):
    """The app starts and dictates with the defaults (toggle, trailing space, sounds, never unload)."""
    app = start(settings=BAD_SETTINGS[bad])
    app.wait("state: ready")
    app.dictate(1)
    app.quit()
    assert app.states() == ["loading", "ready", "recording", "ready"]
    assert app.outputs()[1].endswith(" s ")
    assert ("settings.json unreadable, using defaults" in app.read("app.log")) == (bad == "cut off")
    assert (app.data / "settings.json").read_bytes() == BAD_SETTINGS[bad]  # not overwritten

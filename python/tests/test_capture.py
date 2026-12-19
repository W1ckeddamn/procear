"""Тесты procear.capture / find_exe с поддельной утилитой (и одна интеграционная).

python -m unittest discover -s python/tests -v
"""

import _thread
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))  # пакет из исходников, если он не установлен
import procear  # noqa: E402
from procear import _capture  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
REAL_EXE = REPO / "target" / "release" / "procear.exe"
FAKE_SCRIPT = HERE / "fake_procear.py"
RATE = 48000
WINDOWS = sys.platform == "win32"
windows_only = unittest.skipUnless(WINDOWS, "нужен Windows: фейковый exe — .cmd")

FAKE_VARS = ("FAKE_PROCEAR_LOG", "FAKE_PROCEAR_STDERR", "FAKE_PROCEAR_DATA",
             "FAKE_PROCEAR_CHUNKS", "FAKE_PROCEAR_FOREVER", "FAKE_PROCEAR_EXIT")


def known_frames(n: int) -> np.ndarray:
    """Кадр i: (i, -i / 2) — точно представимо в float32."""
    i = np.arange(n, dtype=np.float32)
    return np.stack([i, -i / 2], axis=1).astype(np.float32)


def process_alive(pid: int) -> bool:
    """Жив ли процесс (Windows: OpenProcess + WaitForSingleObject)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    synchronize = 0x00100000
    h = k32.OpenProcess(synchronize, False, pid)
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(ctypes.c_void_p(h), 0) == 0x102  # WAIT_TIMEOUT
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


def wait_dead(pid: int, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not process_alive(pid):
            return True
        time.sleep(0.05)
    return not process_alive(pid)


@windows_only
class FakeExeCase(unittest.TestCase):
    """Создаёт fake.cmd, который запускает fake_procear.py этим же Python."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.exe = self.dir / "fake.cmd"
        self.exe.write_text(
            f'@"{sys.executable}" "{FAKE_SCRIPT}" %*\r\n@exit /b %ERRORLEVEL%\r\n',
            encoding="utf-8")
        self.log = self.dir / "log.json"
        saved = {k: os.environ.get(k) for k in FAKE_VARS + ("PROCEAR_EXE",)}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        self.addCleanup(self.tmp.cleanup)
        for k in FAKE_VARS:
            os.environ.pop(k, None)
        os.environ["PROCEAR_EXE"] = str(self.exe)
        os.environ["FAKE_PROCEAR_LOG"] = str(self.log)

    def set_data(self, raw: bytes, chunks=None):
        path = self.dir / "data.bin"
        path.write_bytes(raw)
        os.environ["FAKE_PROCEAR_DATA"] = str(path)
        if chunks:
            os.environ["FAKE_PROCEAR_CHUNKS"] = ",".join(map(str, chunks))

    def logged(self) -> dict:
        return json.loads(self.log.read_text(encoding="utf-8"))


class BlocksTests(FakeExeCase):
    def test_exact_blocks_and_short_last_block(self):
        frames = known_frames(2048 * 3 + 100)
        self.set_data(frames.astype("<f4").tobytes())
        with procear.capture("someapp") as cap:
            blocks = list(cap.blocks(2048))
        self.assertEqual([len(b) for b in blocks], [2048, 2048, 2048, 100])
        for b in blocks:
            self.assertEqual(b.dtype, np.float32)
            self.assertEqual(b.shape[1], 2)
        np.testing.assert_array_equal(np.concatenate(blocks), frames)
        self.assertEqual(cap.returncode, 0)
        self.assertEqual(self.logged()["argv"], ["record", "someapp", "--stdout"])

    def test_partial_reads_are_buffered_by_whole_frames(self):
        frames = known_frames(5000)
        # куски не кратны 8 байтам: кадры рвутся между записями
        self.set_data(frames.astype("<f4").tobytes(), chunks=[3, 1001, 13, 7, 4097, 5])
        with procear.capture("someapp") as cap:
            blocks = list(cap.blocks(777))
        self.assertTrue(all(len(b) == 777 for b in blocks[:-1]))
        self.assertEqual(sum(len(b) for b in blocks), 5000)
        np.testing.assert_array_equal(np.concatenate(blocks), frames)

    def test_trailing_partial_frame_is_dropped(self):
        frames = known_frames(10)
        self.set_data(frames.astype("<f4").tobytes() + b"\x01\x02\x03")
        with procear.capture("someapp") as cap:
            got = list(cap.blocks(4))
        self.assertEqual([len(b) for b in got], [4, 4, 2])
        np.testing.assert_array_equal(np.concatenate(got), frames)

    def test_read_single_block_and_end(self):
        self.set_data(known_frames(10).astype("<f4").tobytes())
        with procear.capture("someapp") as cap:
            a = cap.read(6)
            b = cap.read(6)
            c = cap.read(6)
        self.assertEqual((a.shape, b.shape, c.shape), ((6, 2), (4, 2), (0, 2)))
        np.testing.assert_array_equal(b, known_frames(10)[6:])

    def test_exclude_and_duration_are_passed(self):
        self.set_data(b"")
        with procear.capture(1234, exclude=True, duration=1.5) as cap:
            self.assertEqual(list(cap.blocks()), [])
        self.assertEqual(self.logged()["argv"],
                         ["record", "1234", "--stdout", "--exclude", "--duration", "1.5"])

    def test_long_duration_is_not_truncated(self):
        self.set_data(b"")
        with procear.capture("someapp", duration=1234567) as cap:
            list(cap.blocks())
        self.assertEqual(self.logged()["argv"][-2:], ["--duration", "1234567.0"])

    def test_bad_frames_is_error(self):
        self.set_data(b"")
        with procear.capture("someapp") as cap:
            with self.assertRaises(ValueError):
                cap.read(0)


class FailureTests(FakeExeCase):
    MSG = "Ошибка: Процесс «nope» не найден. Посмотрите список запущенных процессов командой `list`."

    def test_startup_failure_raises_with_stderr(self):
        os.environ["FAKE_PROCEAR_STDERR"] = self.MSG + "\n"
        os.environ["FAKE_PROCEAR_EXIT"] = "1"
        with procear.capture("nope") as cap:
            with self.assertRaises(procear.ProcearError) as cm:
                next(cap.blocks())
        text = str(cm.exception)
        self.assertIn("кодом 1", text)
        self.assertIn(self.MSG, text)
        self.assertIn("не найден", cap.stderr_text)

    def test_failure_after_data_yields_data_then_raises(self):
        self.set_data(known_frames(100).astype("<f4").tobytes())
        os.environ["FAKE_PROCEAR_STDERR"] = "Ошибка: устройство пропало"
        os.environ["FAKE_PROCEAR_EXIT"] = "1"
        got = []
        with procear.capture("x") as cap:
            with self.assertRaises(procear.ProcearError) as cm:
                for b in cap.blocks(64):
                    got.append(b)
        self.assertEqual([len(b) for b in got], [64, 36])
        self.assertIn("устройство пропало", str(cm.exception))

    def test_exe_that_cannot_start(self):
        bad = self.dir / "not-an-exe.exe"
        bad.write_bytes(b"garbage")
        with self.assertRaises(procear.ProcearError) as cm:
            procear.capture("x", exe=str(bad))
        self.assertIn("не удалось запустить", str(cm.exception))


class ShutdownTests(FakeExeCase):
    def setUp(self):
        super().setUp()
        os.environ["FAKE_PROCEAR_FOREVER"] = "1"

    def child_pid(self) -> int:
        for _ in range(100):
            if self.log.exists() and self.log.stat().st_size:
                return self.logged()["pid"]
            time.sleep(0.05)
        self.fail("поддельная утилита не запустилась")

    def assert_stopped(self, cap):
        self.assertTrue(cap.closed)
        self.assertIsNotNone(cap._proc.poll())       # cmd.exe
        self.assertTrue(wait_dead(self.child_pid()))  # сам «procear»

    def test_close_stops_child(self):
        cap = procear.capture("x")
        self.assertEqual(cap.read(480).shape, (480, 2))
        t = time.monotonic()
        cap.close()
        self.assertLess(time.monotonic() - t, 8.0)  # не зависает (щедрый запас под нагрузкой)
        self.assert_stopped(cap)
        cap.close()  # повторно — ничего
        with self.assertRaises(procear.ProcearError):
            cap.read(10)

    def test_exit_on_break_from_blocks(self):
        with procear.capture("x") as cap:
            for i, _ in enumerate(cap.blocks(480)):
                if i == 3:
                    break
        self.assert_stopped(cap)

    def test_keyboard_interrupt_inside_with(self):
        with self.assertRaises(KeyboardInterrupt):
            with procear.capture("x") as cap:
                next(cap.blocks(480))
                raise KeyboardInterrupt
        self.assert_stopped(cap)

    def test_ctrl_c_while_reading(self):
        # KeyboardInterrupt приходит в главный поток посреди чтения, как от Ctrl+C
        timer = threading.Timer(0.3, _thread.interrupt_main)
        n = 0
        with self.assertRaises(KeyboardInterrupt):
            with procear.capture("x") as cap:
                timer.start()
                for _ in cap.blocks(480):
                    n += 1
        timer.join()
        self.assertGreater(n, 0)
        self.assert_stopped(cap)


class DurationValidationTests(unittest.TestCase):
    """Проверка duration — до поиска exe и запуска процесса (работает везде)."""

    def test_bad_duration_is_value_error(self):
        for bad in (0, -1, float("nan"), float("inf"), "3", True, [1]):
            with self.subTest(duration=bad):
                with self.assertRaises(ValueError) as cm:
                    procear.capture("x", exe="no-such-exe-xyz", duration=bad)
                self.assertIn("duration", str(cm.exception))
                self.assertIn("положительное", str(cm.exception))


@windows_only
class FindExeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.explicit = self.dir / "explicit.exe"
        self.env_exe = self.dir / "env.exe"
        self.path_dir = self.dir / "bin"
        self.path_dir.mkdir()
        self.on_path = self.path_dir / "procear.exe"
        self.repo = self.dir / "repo"
        (self.repo / "target" / "release").mkdir(parents=True)
        (self.repo / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
        self.tree = self.repo / "target" / "release" / "procear.exe"
        for p in (self.explicit, self.env_exe, self.on_path, self.tree):
            p.write_bytes(b"MZ")

    def patched(self, env_exe=None, path=None, repo=None):
        env = {k: v for k, v in os.environ.items() if k != "PROCEAR_EXE"}
        env["PATH"] = str(path) if path else str(self.dir / "empty")
        if env_exe:
            env["PROCEAR_EXE"] = str(env_exe)
        stack = [mock.patch.dict(os.environ, env, clear=True),
                 mock.patch.object(_capture, "_REPO_ROOT", repo or (self.dir / "norepo"))]
        return stack

    def find(self, explicit=None, **kw):
        p1, p2 = self.patched(**kw)
        with p1, p2:
            return procear.find_exe(explicit)

    def test_order(self):
        all_ = dict(env_exe=self.env_exe, path=self.path_dir, repo=self.repo)
        self.assertEqual(self.find(str(self.explicit), **all_), str(self.explicit))
        self.assertEqual(self.find(**all_), str(self.env_exe))
        self.assertEqual(Path(self.find(path=self.path_dir, repo=self.repo)).resolve(),
                         self.on_path.resolve())
        self.assertEqual(self.find(repo=self.repo), str(self.tree))

    def test_not_found_is_russian_error(self):
        with self.assertRaises(procear.ProcearError) as cm:
            self.find()
        self.assertIn("не найден procear.exe", str(cm.exception))
        self.assertIn("PROCEAR_EXE", str(cm.exception))

    def test_missing_explicit_or_env_is_error(self):
        with self.assertRaises(procear.ProcearError):
            self.find(str(self.dir / "nope.exe"), repo=self.repo)
        with self.assertRaises(procear.ProcearError) as cm:
            self.find(env_exe=self.dir / "nope.exe", repo=self.repo)
        self.assertIn("PROCEAR_EXE", str(cm.exception))

    def test_repo_without_cargo_toml_is_ignored(self):
        (self.repo / "Cargo.toml").unlink()
        with self.assertRaises(procear.ProcearError):
            self.find(repo=self.repo)


def chirp(seconds=0.5):
    t = np.arange(int(seconds * RATE)) / RATE
    ph1 = 2 * np.pi * (800 * t + 200 * t * t / (2 * seconds))
    ph2 = 2 * np.pi * (2000 * t + 300 * t * t / (2 * seconds))
    return (0.4 * np.exp(-3.0 * t / seconds) * (np.sin(ph1) + 0.7 * np.sin(ph2))).astype(np.float32)


def write_wav16(path, mono):
    pcm = np.clip(np.round(mono * 32767), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


class DetectCliTests(FakeExeCase):
    """procear-detect (python -m procear.detect) поверх поддельной утилиты."""

    def run_detect(self, *args):
        env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONIOENCODING="utf-8")
        return subprocess.run([sys.executable, "-m", "procear.detect", *args],
                              capture_output=True, env=env, timeout=60,
                              encoding="utf-8", errors="replace")

    def test_finds_sample_in_stream(self):
        sample = chirp()
        wav = self.dir / "ding.wav"
        write_wav16(wav, sample)
        rng = np.random.default_rng(1)
        stream = (0.02 * rng.standard_normal(4 * RATE)).astype(np.float32)
        i = int(1.5 * RATE)
        stream[i:i + len(sample)] += sample
        stereo = np.stack([stream, stream], axis=1).astype("<f4")
        self.set_data(stereo.tobytes(), chunks=[65536 + 3])
        r = self.run_detect("--app", "game", "--sample", str(wav))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("СОВПАЛО"), 1, r.stdout)
        t = float(r.stdout.split("[")[1].split(" с]")[0])
        self.assertLessEqual(abs(t - 1.5), 0.05)
        self.assertIn("Слушаю «game»", r.stderr)

    def test_child_error_exits_1_with_message(self):
        wav = self.dir / "ding.wav"
        write_wav16(wav, chirp())
        os.environ["FAKE_PROCEAR_STDERR"] = "Ошибка: Процесс «nope» не найден."
        os.environ["FAKE_PROCEAR_EXIT"] = "1"
        r = self.run_detect("--app", "nope", "--sample", str(wav))
        self.assertEqual(r.returncode, 1)
        self.assertIn("Ошибка: procear завершился с кодом 1:\nОшибка: Процесс «nope» не найден.",
                      r.stderr)

    def test_missing_explicit_exe(self):
        wav = self.dir / "ding.wav"
        write_wav16(wav, chirp())
        r = self.run_detect("--app", "x", "--sample", str(wav), "--exe",
                            str(self.dir / "nope.exe"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("Соберите утилиту: cargo build --release или укажите путь через --exe.",
                      r.stderr)


@windows_only
@unittest.skipUnless(REAL_EXE.is_file(), "нет target/release/procear.exe")
class RealExeIntegrationTests(unittest.TestCase):
    def test_record_explorer_one_second(self):
        with procear.capture("explorer", exe=str(REAL_EXE), duration=1) as cap:
            blocks = list(cap.blocks(4800))
        total = sum(len(b) for b in blocks)
        self.assertEqual(cap.returncode, 0, cap.stderr_text)
        self.assertTrue(0.5 * RATE <= total <= 1.5 * RATE, total)
        self.assertTrue(all(b.dtype == np.float32 and b.shape[1] == 2 for b in blocks))
        self.assertTrue(all(len(b) == 4800 for b in blocks[:-1]))
        self.assertTrue(np.all(np.isfinite(np.concatenate(blocks))))
        self.assertIn("Записано", cap.stderr_text)


if __name__ == "__main__":
    unittest.main()

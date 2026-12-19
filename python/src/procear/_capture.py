"""Захват звука приложения через `procear record <app> --stdout`."""

import math
import numbers
import os
import shutil
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import numpy as np

RATE = 48000          # Гц
CHANNELS = 2
FRAME_BYTES = 8       # float32 * 2 канала
STDERR_TAIL = 8192    # сколько последних байт stderr утилиты хранить
STOP_TIMEOUT = 3.0    # секунд на каждый шаг остановки

ENV_EXE = "PROCEAR_EXE"
# python/src/procear/_capture.py -> корень репозитория (только при запуске из исходников)
_REPO_ROOT = Path(__file__).resolve().parents[3]


class ProcearError(Exception):
    """Ошибка запуска или работы procear (сообщение на русском)."""


ProcearError.__module__ = "procear"


def _source_tree_exe():
    if not (_REPO_ROOT / "Cargo.toml").is_file():
        return None
    exe = _REPO_ROOT / "target" / "release" / "procear.exe"
    return exe if exe.is_file() else None


def find_exe(explicit=None) -> str:
    """Путь к procear.exe.

    Порядок: explicit, переменная окружения PROCEAR_EXE, `procear` в PATH,
    target/release/procear.exe в корне репозитория (если пакет запущен
    из исходников). Иначе ProcearError.
    """
    if explicit:
        if not Path(explicit).is_file():
            raise ProcearError(f"не найден {explicit}.")
        return str(explicit)
    env = os.environ.get(ENV_EXE)
    if env:
        if not Path(env).is_file():
            raise ProcearError(f"не найден {env} (из переменной {ENV_EXE}).")
        return env
    found = shutil.which("procear")
    if found:
        return found
    exe = _source_tree_exe()
    if exe is not None:
        return str(exe)
    raise ProcearError(
        "не найден procear.exe. Укажите путь (аргумент exe или переменная "
        f"{ENV_EXE}), добавьте procear в PATH или соберите утилиту в репозитории: "
        "cargo build --release.")


def _check_duration(duration):
    """None или конечное положительное число секунд (float); иначе ValueError."""
    if duration is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, numbers.Real):
        raise ValueError(f"duration: нужно положительное число секунд, а не {duration!r}")
    value = float(duration)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"duration: нужно положительное конечное число секунд, а не {duration!r}")
    return value


class FrameBuffer:
    """Байты float32 LE стерео -> массив (кадры, 2); неполный кадр ждёт следующих байт."""

    def __init__(self):
        self._rest = b""

    def feed(self, data: bytes) -> np.ndarray:
        buf = self._rest + data
        whole = len(buf) // FRAME_BYTES * FRAME_BYTES
        self._rest = buf[whole:]
        return np.frombuffer(buf[:whole], "<f4").astype(np.float32).reshape(-1, CHANNELS)

    @property
    def pending(self) -> int:
        """Сколько байт неполного кадра ждут продолжения."""
        return len(self._rest)


class Capture:
    """Запущенный `procear record <app> --stdout`.

    Блоки — numpy float32 формы (кадры, 2), 48000 Гц. Используйте как
    контекстный менеджер или вызовите close(): дочерний процесс
    останавливается и не остаётся висеть.
    """

    def __init__(self, app, exclude=False, exe=None, duration=None, verbose=False):
        duration = _check_duration(duration)
        self.exe = find_exe(exe)
        self.app = str(app)
        args = [self.exe, "record", self.app, "--stdout"]
        if exclude:
            args.append("--exclude")
        if duration is not None:
            args += ["--duration", repr(duration)]
        self._verbose = verbose
        self._tail = deque()
        self._buf = bytearray()
        self._eof = False
        self._closed = False
        self.returncode = None
        try:
            self._proc = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            raise ProcearError(f"не удалось запустить {self.exe}: {e}") from None
        self._reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self._reader.start()

    # ------------------------------------------------------------ stderr
    def _drain_stderr(self) -> None:
        """Читает stderr утилиты, чтобы канал не переполнился; хранит хвост."""
        pipe = self._proc.stderr
        out = getattr(sys.stderr, "buffer", None) if self._verbose else None
        while True:
            try:
                chunk = pipe.read1(4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            self._tail.append(chunk)
            while sum(len(c) for c in self._tail) > STDERR_TAIL and len(self._tail) > 1:
                self._tail.popleft()
            if out is not None:
                try:
                    out.write(chunk)
                    out.flush()
                except (OSError, ValueError):
                    pass

    @property
    def stderr_text(self) -> str:
        """Последние ~8 КБ stderr утилиты (сообщения, индикатор, ошибки)."""
        return b"".join(self._tail).decode("utf-8", errors="replace").strip()

    # ------------------------------------------------------------ чтение
    def _finish(self) -> None:
        """Поток закончился: дождаться утилиты; ненулевой код -> ProcearError."""
        if self.returncode is None:
            self.returncode = self._proc.wait()
            self._reader.join(timeout=2)
            self._close_pipes()
        if self.returncode != 0 and not self._closed:
            text = self.stderr_text
            msg = f"procear завершился с кодом {self.returncode}"
            raise ProcearError(msg + (f":\n{text}" if text else "."))

    def read(self, frames: int = 2048) -> np.ndarray:
        """Один блок (frames, 2) float32. Короче только в конце потока;
        после конца — пустой (0, 2). Если утилита завершилась с ошибкой
        (например, процесс не найден) — ProcearError с её сообщением."""
        frames = int(frames)
        if frames <= 0:
            raise ValueError("frames: нужно положительное число кадров")
        if self._closed:
            raise ProcearError("захват уже остановлен (close()).")
        need = frames * FRAME_BYTES
        while len(self._buf) < need and not self._eof:
            chunk = self._proc.stdout.read1(need - len(self._buf))
            if chunk:
                self._buf += chunk
            else:
                self._eof = True
        take = min(len(self._buf), need) // FRAME_BYTES * FRAME_BYTES
        data = bytes(self._buf[:take])
        del self._buf[:take]
        if self._eof and len(self._buf) < FRAME_BYTES:
            self._buf.clear()  # неполный кадр в конце потока отбрасывается
        if take == 0 and self._eof:
            self._finish()
        return np.frombuffer(data, "<f4").astype(np.float32).reshape(-1, CHANNELS)

    def blocks(self, frames: int = 2048):
        """Блоки (frames, 2) float32 до конца потока (последний может быть короче)."""
        while True:
            block = self.read(frames)
            if len(block) == 0:
                return
            yield block

    def __iter__(self):
        return self.blocks()

    # ------------------------------------------------------------ остановка
    def _close_pipes(self) -> None:
        # stderr не закрываем, пока его читает поток: закрытие может зависнуть,
        # если канал держит ещё живой внук (например, когда exe — обёртка .cmd).
        pipes = [self._proc.stdout]
        if not self._reader.is_alive():
            pipes.append(self._proc.stderr)
        for pipe in pipes:
            try:
                pipe.close()
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        """Остановить утилиту (повторный вызов ничего не делает)."""
        if self._closed:
            return
        self._closed = True
        p = self._proc
        try:
            p.stdout.close()  # утилита корректно завершается, когда канал закрыт
        except (OSError, ValueError):
            pass
        try:
            p.wait(timeout=STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if self.returncode is None:
            self.returncode = p.returncode
        self._reader.join(timeout=2)
        self._close_pipes()

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            if not self._closed and hasattr(self, "_proc"):
                self.close()
        except Exception:
            pass


def capture(app, exclude=False, exe=None, *, duration=None, verbose=False) -> Capture:
    """Запустить захват звука приложения app (имя процесса или PID).

    exclude=True — всё, кроме приложения; exe — путь к procear.exe
    (см. find_exe); duration — остановиться через столько секунд;
    verbose=True — пересылать stderr утилиты в наш stderr.
    """
    return Capture(app, exclude=exclude, exe=exe, duration=duration, verbose=verbose)

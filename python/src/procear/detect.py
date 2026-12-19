"""Поиск известного звука в звуке одного приложения.

Слушает приложение через procear.capture (`procear record <app> --stdout`,
float32 LE, стерео, 48000 Гц) и печатает строку при каждом совпадении
с образцом:

    procear-detect --app chrome --sample ding.wav --threshold 0.7
    (или python -m procear.detect ...)
    [12.30 с] СОВПАЛО  score=0.93

Окно потока той же длины, что образец, оценивается каждые 100 мс;
оценка — косинусное сходство признаков окна и образца (0..1, не зависит
от громкости). Признаки (--features):

* mel (по умолчанию): лог-мел спектрограмма (n_fft 1024, hop 256, 64 полосы,
  дБ), из каждой полосы вычитается фон — медиана полосы за ~1 с звука перед
  окном (у образца — минимум полосы в самом образце); отрицательное -> 0.
  Остаётся только то, что громче постоянного фона (например, музыки).
* legacy: модуль STFT (окно Ханна) без вычитания фона, как раньше.
* shot: для резких звуков (выстрелов). Признаки как у mel, но берётся
  квадратный корень превышения над фоном (громкие полосы меньше
  перевешивают), и оценка умножается на «ворота атаки»: насколько
  общая громкость кадра у начала звука выросла над средней громкостью
  ~190 мс перед ним (0 при росте <= 8 дБ, 1 при >= 20 дБ, линейно между).

Порог можно подобрать автоматически: --calibrate СЕКУНДЫ (сначала слушать
без образца) или --calibrate-wav ФАЙЛ; порог = min(0.99, максимум + 0.05).

Чистая логика на numpy (load_sample, spectrogram, log_mel,
subtract_background, similarity, calibrated_threshold, frame_energy_db,
onset_rise, onset_gate, sample_onset_frame, shot_features, Detector,
StereoDecoder) отделена от запуска процесса и CLI (run, main).
"""

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

from ._capture import FrameBuffer, ProcearError, capture, find_exe

RATE = 48000
N_FFT = 1024
HOP = 256
EVAL_SECONDS = 0.1   # шаг оценки
MERGE_SECONDS = 1.0  # совпадения ближе этого объединяются
FRAME_BYTES = 8      # float32 * 2 канала

FEATURES = ("mel", "legacy", "shot")
N_MELS = 64
MEL_FMIN = 20.0
BG_SECONDS = 1.0                               # фон для режима mel
BG_FRAMES = int(round(BG_SECONDS * RATE / HOP))  # 188 кадров
TOP_DB = 60.0
CALIBRATE_MARGIN = 0.05
CALIBRATE_CAP = 0.99

# режим shot: ворота атаки
ONSET_HIST = 35        # кадров истории для средней громкости (~190 мс)
ONSET_GAP = 2          # история кончается за столько кадров до текущего
ONSET_MIN_HIST = 8     # меньше кадров истории (начало потока) -> рост 0
ONSET_LO_DB = 8.0      # рост <= этого -> ворота 0
ONSET_HI_DB = 20.0     # рост >= этого -> ворота 1
ONSET_BEFORE = 13      # атака ищется в кадрах [o - BEFORE, o + AFTER),
ONSET_AFTER = 15       # o — кадр атаки в образце


# ---------------------------------------------------------------- чистая логика

class SampleError(Exception):
    """Образец не подходит (сообщение на русском)."""


# (файл ..., винительный, именительный)
_WAV_NAMES = {
    "sample": ("Файл образца", "образец", "Образец"),
    "calib": ("Файл калибровки", "файл калибровки", "Файл калибровки"),
}


def load_sample(path, role: str = "sample") -> np.ndarray:
    """Читает WAV 48000 Гц, 16 бит PCM; возвращает моно float32 в [-1, 1].

    role — для текста ошибок: "sample" (образец) или "calib" (файл калибровки).
    """
    file_, acc, nom = _WAV_NAMES[role]
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            width = w.getsampwidth()
            channels = w.getnchannels()
            data = w.readframes(w.getnframes())
    except FileNotFoundError:
        raise SampleError(f"{file_} не найден: {path}") from None
    except (wave.Error, EOFError) as e:
        raise SampleError(
            f"Не удалось прочитать {acc} {path} как WAV 16 бит PCM ({e}). "
            "Запишите его с флагом --pcm16."
        ) from None
    except OSError as e:
        raise SampleError(f"Не удалось открыть {acc} {path}: {e}") from None
    if rate != RATE:
        raise SampleError(f"{nom} должен быть 48000 Гц, а в файле {rate} Гц: {path}")
    if width != 2:
        raise SampleError(
            f"{nom} должен быть 16-битным PCM, а в файле {width * 8} бит: {path}. "
            "Запишите его с флагом --pcm16."
        )
    x = np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
    x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    if len(x) < N_FFT:
        raise SampleError(
            f"{nom} слишком короткий: {len(x)} сэмплов, нужно не меньше {N_FFT} "
            f"(~{N_FFT / RATE * 1000:.0f} мс): {path}"
        )
    return x.astype(np.float32)


_HANN = np.hanning(N_FFT).astype(np.float32)


def spectrogram(x: np.ndarray) -> np.ndarray:
    """Модуль STFT: (кадры, N_FFT // 2 + 1). Без дополнения нулями."""
    x = np.asarray(x, np.float32)
    if len(x) < N_FFT:
        return np.zeros((0, N_FFT // 2 + 1), np.float32)
    n = 1 + (len(x) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:n]
    return np.abs(np.fft.rfft(frames * _HANN, axis=1)).astype(np.float32)


def mel_filterbank(n_mels: int = N_MELS, n_fft: int = N_FFT, rate: int = RATE,
                   fmin: float = MEL_FMIN, fmax: float = None) -> np.ndarray:
    """Треугольные мел-фильтры (шкала HTK): (n_mels, n_fft // 2 + 1)."""
    fmax = rate / 2 if fmax is None else fmax

    def to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, np.float64) / 700.0)

    def to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, np.float64) / 2595.0) - 1.0)

    edges = to_hz(np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2))
    bins = np.arange(n_fft // 2 + 1) * rate / n_fft
    fb = np.zeros((n_mels, len(bins)), np.float64)
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
        if fb[i].sum() == 0.0:  # полоса уже шага бинов: берём ближайший бин
            fb[i, int(np.argmin(np.abs(bins - mid)))] = 1.0
    return fb.astype(np.float32)


_MEL_FB = mel_filterbank()


def log_mel(x: np.ndarray) -> np.ndarray:
    """Лог-мел спектрограмма в дБ: (кадры, N_MELS). Тишина даёт -100 дБ."""
    power = spectrogram(x).astype(np.float64) ** 2
    return (10.0 * np.log10(power @ _MEL_FB.T.astype(np.float64) + 1e-10)).astype(np.float32)


def subtract_background(window: np.ndarray, history) -> np.ndarray:
    """Вычитает фон по полосам: остаётся только то, что громче фона (дБ, >= 0).

    Фон полосы — медиана этой полосы по кадрам history (звук перед окном,
    около 1 с). Если истории нет (образец, начало потока), фон — минимум
    полосы в самом окне. Фон не ниже «максимум окна - TOP_DB», чтобы почти
    пустые полосы не получали веса.
    """
    window = np.asarray(window, np.float32)
    if len(window) == 0:
        return window
    if history is not None and len(history) > 0:
        bg = np.median(np.asarray(history, np.float32), axis=0)
    else:
        bg = window.min(axis=0)
    bg = np.maximum(bg, window.max() - TOP_DB)
    return np.maximum(window - bg, 0.0).astype(np.float32)


def frame_energy_db(lm: np.ndarray) -> np.ndarray:
    """Общая громкость кадра (дБ) по лог-мел спектрограмме (кадры, полосы)."""
    lm = np.asarray(lm, np.float64)
    if len(lm) == 0:
        return np.zeros(0)
    return 10.0 * np.log10((10.0 ** (lm / 10.0)).sum(axis=1) + 1e-10)


def onset_rise(energy_db, frames=None, valid_from: int = 0,
               min_hist: int = ONSET_MIN_HIST) -> np.ndarray:
    """Рост громкости кадра над средней громкостью перед ним (дБ).

    Для кадра f история — кадры [f - ONSET_HIST - ONSET_GAP, f - ONSET_GAP)
    (не раньше valid_from), средняя по мощности. Если кадров истории меньше
    min_hist, рост 0. frames — какие кадры считать (по умолчанию все).
    """
    e = np.asarray(energy_db, np.float64)
    frames = np.arange(len(e)) if frames is None else np.asarray(frames, int)
    c = np.concatenate(([0.0], np.cumsum(10.0 ** (e / 10.0))))
    out = np.zeros(len(frames))
    for i, f in enumerate(frames):
        hi = f - ONSET_GAP
        lo = max(valid_from, f - ONSET_GAP - ONSET_HIST, 0)
        if hi - lo < max(1, min_hist):
            continue
        mean = (c[hi] - c[lo]) / (hi - lo)
        out[i] = e[f] - 10.0 * np.log10(mean + 1e-10)
    return out


def onset_gate(rise_db: float) -> float:
    """Ворота атаки: 0 при росте <= ONSET_LO_DB, 1 при >= ONSET_HI_DB."""
    g = (float(rise_db) - ONSET_LO_DB) / (ONSET_HI_DB - ONSET_LO_DB)
    return float(min(1.0, max(0.0, g)))


def sample_onset_frame(lm: np.ndarray) -> int:
    """Кадр атаки образца: самый большой рост громкости над предыдущими
    кадрами образца, не позже самого громкого кадра (атака идёт до пика;
    так более тихий посторонний звук в хвосте образца не принимается за
    атаку). Если заметного роста нет (образец начинается прямо со звука) — 0."""
    e = frame_energy_db(lm)
    if len(e) == 0:
        return 0
    peak = int(np.argmax(e))
    rise = onset_rise(e, np.arange(peak + 1), min_hist=1)
    f = int(np.argmax(rise))
    return f if rise[f] >= ONSET_LO_DB else 0


def shot_features(window_lm: np.ndarray, history) -> np.ndarray:
    """Признаки режима shot: корень из превышения над фоном (дБ ** 0.5)."""
    return np.sqrt(subtract_background(window_lm, history))


def calibrated_threshold(scores) -> float:
    """Порог по оценкам звука без образца: min(0.99, максимум + 0.05)."""
    scores = np.asarray(scores, np.float64).ravel()
    if scores.size == 0:
        raise ValueError("нет ни одной оценки для калибровки")
    return float(min(CALIBRATE_CAP, scores.max() + CALIBRATE_MARGIN))


def calibrate(sample: np.ndarray, audio: np.ndarray, features: str = "legacy") -> float:
    """Порог по записи звука без образца (то же правило, что calibrated_threshold)."""
    d = Detector(sample, float("inf"), features=features)
    d.feed(audio)
    d.flush()
    return calibrated_threshold(d.scores)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Косинусное сходство двух спектрограмм одной формы (0..1; 0 для тишины)."""
    if a.shape != b.shape:
        raise ValueError(f"разные формы спектрограмм: {a.shape} и {b.shape}")
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(min(1.0, np.dot(a, b) / (na * nb)))


class Detector:
    """Потоковый детектор образца.

    feed() принимает моно float32 кусками любого размера. Внутри — кольцевой
    буфер длиной с образец. Окно оценивается, когда его конец попадает на
    сетку: окна начинаются в 0, 0.1, 0.2 ... с от первого поданного сэмпла
    (первое окно — как только набралась длина образца). Поэтому результат
    не зависит от того, как поток порезан на куски.

    Время совпадения — начало окна в секундах от первого сэмпла (то есть
    примерно момент начала звука). Время пика уточняется параболой по оценкам
    соседних окон сетки (сдвиг не больше ±50 мс), потому что кривая оценки
    несимметрична: у звука с резкой атакой «позднее» окно получает больше,
    чем «раннее». Оценка в результате — оценка лучшего окна сетки.

    Объединение (время здесь — по сетке): окно с оценкой >= threshold
    становится «кандидатом». Пока следующие окна с оценкой >= threshold
    начинаются меньше чем через 1 с после текущего лучшего кандидата,
    остаётся лучший по оценке (при равенстве — более ранний). Кандидат
    выдаётся, когда обработано первое окно, которое начинается не раньше
    чем через 1 с после него (или при flush()). Решение по каждому окну
    принимается на одну оценку позже (нужен правый сосед для уточнения).
    Значит, совпадение сообщается с задержкой: примерно через
    длина образца + 1.1 с после начала звука, и выданные совпадения всегда
    отстоят друг от друга (по сетке) минимум на 1 с.
    """

    def __init__(self, sample: np.ndarray, threshold: float, rate: int = RATE,
                 features: str = "legacy", keep_scores: bool = True):
        sample = np.asarray(sample, np.float32)
        if len(sample) < N_FFT:
            raise ValueError(f"образец короче {N_FFT} сэмплов")
        if features not in FEATURES:
            raise ValueError(f"неизвестный режим признаков: {features}")
        self.features = features
        self.threshold = float(threshold)
        self.rate = rate
        self.length = len(sample)
        self.step = max(1, int(round(EVAL_SECONDS * rate)))
        self.merge = MERGE_SECONDS
        # Режимы mel и shot хранят ещё ~1 с звука перед окном — для фона.
        self._hist = BG_FRAMES * HOP if features in ("mel", "shot") else 0
        self._span = self.length + self._hist
        if features == "mel":
            self._ref = subtract_background(log_mel(sample), None)
        elif features == "shot":
            lm = log_mel(sample)
            self._ref = shot_features(lm, None)
            self._onset = sample_onset_frame(lm)
        else:
            self._ref = spectrogram(sample)
        self.keep_scores = keep_scores
        self.scores = []               # оценки всех окон сетки (если keep_scores)
        self.max_score = None          # максимальная оценка за всё время
        self._quiet_t = None           # окна с t <= этого не становятся кандидатами
        self._ring = np.zeros(self._span, np.float32)
        self._pos = 0                  # куда писать следующий сэмпл
        self._total = 0                # всего подано сэмплов
        self._next_end = self.length   # конец следующего оцениваемого окна
        self._best = None              # (время, оценка, время по сетке) кандидата
        self._prev = None              # последняя оценённая точка (t, оценка)
        self._prev_left = None         # оценка точки перед ней

    def set_threshold(self, threshold: float) -> None:
        """Новый порог (после калибровки). Окна, уже оценённые к этому
        моменту, совпадением не считаются."""
        self.threshold = float(threshold)
        if self._prev is not None:
            self._quiet_t = self._prev[0]
        self._best = None

    def _write(self, x: np.ndarray) -> None:
        n = len(x)
        if n >= self._span:
            self._ring[:] = x[-self._span:]
            self._pos = 0
            return
        first = min(n, self._span - self._pos)
        self._ring[self._pos:self._pos + first] = x[:first]
        self._ring[:n - first] = x[first:]
        self._pos = (self._pos + n) % self._span

    def _window(self) -> np.ndarray:
        return np.concatenate((self._ring[self._pos:], self._ring[:self._pos]))

    def _score(self) -> float:
        buf = self._window()  # последние _span сэмплов, конец = конец окна
        if self.features == "legacy":
            return similarity(spectrogram(buf), self._ref)
        lm = log_mel(buf)
        start = self._next_end - self._span  # < 0: начало буфера ещё нули
        first_valid = max(0, -(start // HOP)) if start < 0 else 0
        # кадры истории целиком до начала окна: k * HOP + N_FFT <= _hist
        last = (self._hist - N_FFT) // HOP + 1
        history = lm[first_valid:last] if first_valid < last else None
        if self.features == "mel":
            cur = subtract_background(lm[BG_FRAMES:], history)
            return similarity(cur, self._ref)
        cur = shot_features(lm[BG_FRAMES:], history)
        sim = similarity(cur, self._ref)
        if sim == 0.0:
            return 0.0
        lo = max(0, BG_FRAMES + self._onset - ONSET_BEFORE)
        hi = min(len(lm), BG_FRAMES + self._onset + ONSET_AFTER)
        rise = onset_rise(frame_energy_db(lm), np.arange(lo, hi), valid_from=first_valid)
        return sim * onset_gate(rise.max() if len(rise) else 0.0)

    def _refine(self, t: float, left, score: float, right) -> float:
        """Уточняет время пика параболой по трём соседним оценкам сетки."""
        if left is None or right is None:
            return t
        denom = left - 2.0 * score + right
        if denom >= 0.0:  # не вершина
            return t
        shift = 0.5 * (left - right) / denom
        shift = max(-0.5, min(0.5, shift))
        return t + shift * self.step / self.rate

    def _consider(self, t: float, left, score: float, right) -> list:
        """Обрабатывает точку сетки t, когда известны её соседи (или их нет)."""
        out = []
        if self._best is not None and t - self._best[2] >= self.merge - 1e-9:
            out.append(self._best[:2])
            self._best = None
        quiet = self._quiet_t is not None and t <= self._quiet_t + 1e-9
        if score >= self.threshold and not quiet:
            if self._best is None or score > self._best[1]:
                # (уточнённое время, оценка, время по сетке — для объединения)
                self._best = (self._refine(t, left, score, right), score, t)
        return out

    def _evaluate(self, t: float, score: float) -> list:
        # Решение по точке принимается на одну оценку позже, чтобы знать
        # правого соседа для уточнения времени.
        out = []
        if self._prev is not None:
            pt, ps = self._prev
            out = self._consider(pt, self._prev_left, ps, score)
            self._prev_left = ps
        self._prev = (t, score)
        return out

    def feed(self, samples: np.ndarray) -> list:
        """Подать кусок моно-звука; вернуть список (время_с, оценка)."""
        x = np.asarray(samples, np.float32).ravel()
        out = []
        i = 0
        while i < len(x):
            n = min(len(x) - i, self._next_end - self._total)
            self._write(x[i:i + n])
            self._total += n
            i += n
            if self._total == self._next_end:
                t = (self._next_end - self.length) / self.rate
                score = self._score()
                if self.keep_scores:
                    self.scores.append(score)
                if self.max_score is None or score > self.max_score:
                    self.max_score = score
                out += self._evaluate(t, score)
                self._next_end += self.step
        return out

    def flush(self) -> list:
        """Конец потока: выдать отложенного кандидата, если он есть."""
        out = []
        if self._prev is not None:
            pt, ps = self._prev
            out += self._consider(pt, self._prev_left, ps, None)
            self._prev = None
            self._prev_left = None
        if self._best is not None:
            out.append(self._best[:2])
            self._best = None
        return out


class StereoDecoder:
    """Байты float32 LE стерео -> моно float32; неполный кадр ждёт следующих байт."""

    def __init__(self):
        self._frames = FrameBuffer()

    def feed(self, data: bytes) -> np.ndarray:
        return to_mono(self._frames.feed(data))


def to_mono(block: np.ndarray) -> np.ndarray:
    """(кадры, 2) -> моно float32 (среднее каналов)."""
    if len(block) == 0:
        return np.zeros(0, np.float32)
    return block.mean(axis=1, dtype=np.float32)


# ---------------------------------------------------------------- процесс и CLI

READ_FRAMES = 4800  # 0.1 с


def _print_match(t: float, score: float) -> None:
    print(f"[{t:.2f} с] СОВПАЛО  score={score:.2f}", flush=True)


DEFAULT_THRESHOLD = 0.7
DEFAULT_FEATURES = "mel"
SIMILAR_WARN = CALIBRATE_CAP - CALIBRATE_MARGIN


def _print_calibration(th: float, max_score: float, seconds: float, out=sys.stderr) -> None:
    print(f"Калибровка: максимум оценки {max_score:.2f} за {seconds:.1f} с, "
          f"порог {th:.2f}.", file=out, flush=True)
    if max_score >= SIMILAR_WARN:
        print("Внимание: звук без образца уже очень похож на образец; "
              "срабатывания будут ненадёжны.", file=sys.stderr, flush=True)


def run(args) -> int:
    try:
        sample = load_sample(args.sample)
    except SampleError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    threshold = args.threshold
    if args.calibrate_wav is not None and (threshold is None or args.app is None):
        try:
            audio = load_sample(args.calibrate_wav, role="calib")
            d = Detector(sample, float("inf"), features=args.features)
            d.feed(audio)
            d.flush()
            th = calibrated_threshold(d.scores)
        except SampleError as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return 1
        except ValueError:
            print(f"Ошибка: файл калибровки короче образца: {args.calibrate_wav}",
                  file=sys.stderr)
            return 1
        _print_calibration(th, d.max_score, len(audio) / RATE,
                           out=sys.stdout if args.app is None else sys.stderr)
        if args.app is None:
            return 0
        threshold = th
    elif args.threshold is not None and (args.calibrate_wav or args.calibrate):
        print("Задан --threshold: калибровка не выполняется.", file=sys.stderr)

    calibrate_samples = 0
    if args.calibrate and threshold is None:
        calibrate_samples = int(round(args.calibrate * RATE))
    if threshold is None:
        threshold = DEFAULT_THRESHOLD

    if args.exe is not None and not Path(args.exe).is_file():
        print(f"Ошибка: не найден {args.exe}. Соберите утилиту: cargo build --release "
              "или укажите путь через --exe.", file=sys.stderr)
        return 1
    try:
        exe = find_exe(args.exe)
    except ProcearError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    detector = Detector(sample, float("inf") if calibrate_samples else threshold,
                        features=args.features, keep_scores=False)
    try:
        cap = capture(args.app, exe=exe, verbose=args.verbose)
    except ProcearError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    with cap:
        return _listen(args, cap, sample, detector, threshold, calibrate_samples)


def _listen(args, cap, sample, detector, threshold, calibrate_samples) -> int:
    if calibrate_samples:
        print(f"Слушаю «{args.app}», образец {len(sample) / RATE:.2f} с, признаки "
              f"{args.features}. Калибровка {args.calibrate:g} с: в это время "
              "образец не должен звучать. Остановить: Ctrl+C.", file=sys.stderr, flush=True)
    else:
        print(f"Слушаю «{args.app}», образец {len(sample) / RATE:.2f} с, признаки "
              f"{args.features}, порог {threshold:.2f}. Остановить: Ctrl+C.",
              file=sys.stderr, flush=True)

    fed = 0
    try:
        for block in cap.blocks(READ_FRAMES):
            x = to_mono(block)
            if calibrate_samples and fed + len(x) >= calibrate_samples:
                cut = calibrate_samples - fed
                detector.feed(x[:cut])
                fed += cut
                x = x[cut:]
                if detector.max_score is None:
                    print(f"Калибровка не набрала ни одного окна; порог "
                          f"{DEFAULT_THRESHOLD}.", file=sys.stderr, flush=True)
                    detector.set_threshold(DEFAULT_THRESHOLD)
                else:
                    th = calibrated_threshold([detector.max_score])
                    _print_calibration(th, detector.max_score, args.calibrate)
                    detector.set_threshold(th)
                calibrate_samples = 0
            fed += len(x)
            for t, score in detector.feed(x):
                _print_match(t, score)
    except KeyboardInterrupt:
        for t, score in detector.flush():
            _print_match(t, score)
        cap.close()
        print("Остановлено.", file=sys.stderr)
        return 0
    except ProcearError as e:  # утилита завершилась с ненулевым кодом
        for t, score in detector.flush():
            _print_match(t, score)
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    for t, score in detector.flush():
        _print_match(t, score)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Печатает строку, когда в звуке приложения слышен образец.")
    ap.add_argument("--app", help="имя процесса или PID (не нужен только для "
                                  "--calibrate-wav без поиска)")
    ap.add_argument("--sample", required=True,
                    help="образец: WAV 48000 Гц, 16 бит PCM (record ... --pcm16)")
    ap.add_argument("--threshold", type=float, default=None,
                    help=f"порог оценки 0..1 (по умолчанию {DEFAULT_THRESHOLD}); "
                         "если задан, калибровка не выполняется")
    ap.add_argument("--features", choices=FEATURES, default=DEFAULT_FEATURES,
                    help=f"признаки: mel (лог-мел с вычитанием фона), shot (как mel, плюс "
                         f"проверка резкой атаки; для выстрелов) или legacy (модуль "
                         f"STFT, как раньше); по умолчанию {DEFAULT_FEATURES}")
    cal = ap.add_mutually_exclusive_group()
    cal.add_argument("--calibrate", type=float, metavar="СЕКУНДЫ",
                     help="первые СЕКУНДЫ только слушать (образец не должен звучать), "
                          "затем порог = min(0.99, максимум оценки + 0.05)")
    cal.add_argument("--calibrate-wav", metavar="ФАЙЛ",
                     help="порог по записи без образца (WAV 48000 Гц, 16 бит PCM); "
                          "без --app только напечатать порог")
    ap.add_argument("--exe", default=None,
                    help="путь к procear.exe (по умолчанию: переменная PROCEAR_EXE, "
                         "procear в PATH, target/release/procear.exe в корне "
                         "репозитория при запуске из исходников)")
    ap.add_argument("--verbose", action="store_true",
                    help="показывать stderr утилиты (индикатор уровня и сообщения)")
    args = ap.parse_args(argv)
    if args.app is None and args.calibrate_wav is None:
        ap.error("нужен --app (без него можно только --calibrate-wav)")
    if args.calibrate is not None and args.calibrate <= 0:
        ap.error("--calibrate: нужно положительное число секунд")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())

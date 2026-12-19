"""Стенд точности procear.detect: выстрел на фоне музыки (всё синтетическое).

    python python/tools/bench.py            # итоговые (отложенные) зёрна
    python python/tools/bench.py --seed 1   # зёрна для отладки признаков

Для каждой «песни» (темп, тональность, аккорды, бочка — из зерна):
  * образец — синтетический выстрел (шумовой импульс с быстрым
    экспоненциальным затуханием + затухающий низкий «удар»);
  * поток с выстрелами — 60 с музыки, в которую подмешаны выстрелы
    (каждые 2.5..4 с) при отношении выстрел/музыка -10, -5, 0, +5 дБ
    (по RMS выстрела за его длину и RMS музыки);
  * чистая музыка — 5 мин без выстрелов (ложные срабатывания);
  * калибровка — отдельные 30 с той же песни (как --calibrate 30).
Выстрел в потоке — тот же сэмпл, что и образец (в играх звук один и тот же).

Метрики: полнота — доля выстрелов, у которых есть совпадение не дальше
100 мс от настоящего времени; ложные/ч — совпадения на чистой музыке в час.
Только numpy, детерминировано (фиксированные зёрна).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # python/src
from procear import detect  # noqa: E402

RATE = detect.RATE
LEVELS_DB = (-10, -5, 0, 5)
SHOT_SECONDS = 0.4
STREAM_SECONDS = 60.0
CLEAN_SECONDS = 300.0
CALIB_SECONDS = 30.0
TOLERANCE = 0.1
FIXED_THRESHOLD = 0.7   # порог по умолчанию в procear.detect
SONGS = 3
FINAL_SEED = 2026       # итоговая таблица; при подборе признаков использовались другие


# ---------------------------------------------------------------- синтез

def gunshot(rng) -> np.ndarray:
    n = int(SHOT_SECONDS * RATE)
    t = np.arange(n) / RATE
    attack = np.minimum(1.0, t / 0.002)
    burst = rng.standard_normal(n) * np.exp(-t / 0.03)
    body = np.convolve(rng.standard_normal(n), np.ones(8) / 8, "same") * np.exp(-t / 0.06)
    f0, f1 = 110.0, 40.0
    phase = 2 * np.pi * (f1 * t + (f0 - f1) * 0.05 * (1 - np.exp(-t / 0.05)))
    thump = np.sin(phase) * np.exp(-t / 0.09)
    x = attack * (burst + 1.5 * body + 0.8 * thump)
    return (x / np.abs(x).max()).astype(np.float32)


class Song:
    """Параметры песни; section() даёт новые куски той же песни."""

    def __init__(self, rng):
        self.tempo = float(rng.uniform(90, 140))
        root = float(rng.uniform(110, 220))
        steps = rng.choice([0, 2, 3, 5, 7, 8, 9, 10], size=6, replace=False)
        self.chords = []
        for s in steps:
            third = 3 if rng.random() < 0.5 else 4
            self.chords.append([root * 2 ** ((s + k) / 12) for k in (0, third, 7, 12)])
        self.harm = rng.uniform(0.2, 0.7, size=6)
        self.kick_level = float(rng.uniform(0.6, 1.2))
        self.stab_decay = float(rng.uniform(0.08, 0.25))

    def section(self, seconds: float, rng) -> np.ndarray:
        n = int(seconds * RATE)
        out = np.zeros(n + RATE, np.float64)
        beat = 60.0 / self.tempo
        eighth = beat / 2
        # аккордовые «стабы» на каждой восьмой, смена аккорда раз в такт
        stab_n = int(0.4 * RATE)
        ts = np.arange(stab_n) / RATE
        env = np.exp(-ts / self.stab_decay) * np.minimum(1.0, ts / 0.005)
        cache = {}
        k = 0
        chord = 0
        while k * eighth < seconds:
            if k % 8 == 0:
                chord = int(rng.integers(len(self.chords)))
            if rng.random() < 0.85:
                if chord not in cache:
                    w = np.zeros(stab_n)
                    for f in self.chords[chord]:
                        for h, a in enumerate(self.harm, start=1):
                            if f * h < RATE / 2:
                                w += (a ** (h - 1)) * np.sin(2 * np.pi * f * h * ts)
                    cache[chord] = w * env
                i = int(k * eighth * RATE)
                vel = rng.uniform(0.6, 1.0)
                out[i:i + stab_n] += vel * cache[chord]
            k += 1
        # бочка на каждую долю
        kn = int(0.3 * RATE)
        tk = np.arange(kn) / RATE
        kphase = 2 * np.pi * (45 * tk + (120 - 45) * 0.03 * (1 - np.exp(-tk / 0.03)))
        kick = np.sin(kphase) * np.exp(-tk / 0.12)
        k = 0
        while k * beat < seconds:
            i = int(k * beat * RATE)
            out[i:i + kn] += self.kick_level * 8.0 * kick
            k += 1
        out = out[:n]
        out += 0.001 * rng.standard_normal(n) * np.abs(out).max()  # шум
        return (0.1 * out / np.sqrt(np.mean(out ** 2))).astype(np.float32)


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


def shot_times(rng, seconds: float) -> list:
    times = []
    t = 2.0 + rng.uniform(0, 1)
    while t < seconds - 1.5:
        times.append(round(t, 4))
        t += rng.uniform(2.5, 4.0)
    return times


def mix(music, shot, times, level_db) -> np.ndarray:
    out = music.copy()
    g = rms(music) * 10 ** (level_db / 20) / rms(shot)
    for t in times:
        i = int(round(t * RATE))
        out[i:i + len(shot)] += g * shot
    return out


# ---------------------------------------------------------------- оценка

def window_scores(sample, audio, features) -> list:
    d = detect.Detector(sample, float("inf"), features=features)
    d.feed(audio)
    d.flush()
    return d.scores


def replay(sample, scores, threshold, features) -> list:
    """Совпадения детектора для готовых оценок окон (та же логика объединения)."""
    d = detect.Detector(sample, threshold, features=features)
    out = []
    for i, s in enumerate(scores):
        out += d._evaluate(i * d.step / d.rate, s)
    return out + d.flush()


def recall(matches, times) -> int:
    return sum(any(abs(m[0] - t) <= TOLERANCE for m in matches) for t in times)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Стенд точности procear.detect")
    ap.add_argument("--seed", type=int, default=FINAL_SEED)
    ap.add_argument("--songs", type=int, default=SONGS)
    args = ap.parse_args(argv)
    t0 = time.time()

    modes = ("legacy", "mel")
    # hits[(mode, kind)][level] = [найдено, всего]; fa[(mode, kind)] = [ложных, часов]
    hits, fa, ths, extra = {}, {}, {}, {}
    for song_i in range(args.songs):
        rng = np.random.default_rng([args.seed, song_i])
        song = Song(rng)
        shot = gunshot(rng)
        calib = song.section(CALIB_SECONDS, rng)
        clean = song.section(CLEAN_SECONDS, rng)
        streams = []
        for level in LEVELS_DB:
            times = shot_times(rng, STREAM_SECONDS)
            streams.append((level, times, mix(song.section(STREAM_SECONDS, rng), shot, times, level)))
        for mode in modes:
            cal_th = detect.calibrated_threshold(window_scores(shot, calib, mode))
            clean_scores = window_scores(shot, clean, mode)
            stream_scores = [(lv, tm, window_scores(shot, x, mode)) for lv, tm, x in streams]
            for kind, th in (("fixed", FIXED_THRESHOLD), ("calibrated", cal_th)):
                key = (mode, kind)
                ths.setdefault(key, []).append(th)
                m = replay(shot, clean_scores, th, mode)
                f = fa.setdefault(key, [0, 0.0])
                f[0] += len(m)
                f[1] += CLEAN_SECONDS / 3600
                for lv, tm, sc in stream_scores:
                    m = replay(shot, sc, th, mode)
                    h = hits.setdefault(key, {}).setdefault(lv, [0, 0])
                    h[0] += recall(m, tm)
                    h[1] += len(tm)
                    e = extra.setdefault(key, [0, 0.0])
                    e[0] += sum(all(abs(x[0] - t) > TOLERANCE for t in tm) for x in m)
                    e[1] += STREAM_SECONDS / 3600
            # распределение оценок: настоящие окна против музыки
            true_best = []
            for lv, tm, sc in stream_scores:
                for t in tm:
                    i = int(round(t / 0.1))
                    true_best.append(max(sc[max(0, i - 1):i + 2]))
            print(f"песня {song_i} {mode:6s}: музыка max={max(clean_scores):.3f} "
                  f"p99={np.percentile(clean_scores, 99):.3f}; калибровка={cal_th:.3f}; "
                  f"выстрел медиана={np.median(true_best):.3f} min={min(true_best):.3f}",
                  file=sys.stderr, flush=True)

    print(f"Стенд procear.detect: зерно {args.seed}, песен {args.songs}, "
          f"поток {STREAM_SECONDS:.0f} с на уровень, чистая музыка "
          f"{args.songs * CLEAN_SECONDS / 60:.0f} мин, допуск {TOLERANCE * 1000:.0f} мс")
    head = " | ".join(f"{lv:+d} дБ" for lv in LEVELS_DB)
    print(f"| признаки | порог | {head} | ложные/ч (чистая музыка) | лишние/ч (поток с выстрелами) |")
    print("|---|---|" + "---|" * len(LEVELS_DB) + "---|---|")
    for mode in modes:
        for kind in ("fixed", "calibrated"):
            key = (mode, kind)
            t = ths[key]
            label = (f"фикс. {FIXED_THRESHOLD}" if kind == "fixed" else
                     "калибр. " + "/".join(f"{x:.2f}" for x in t))
            cells = []
            for lv in LEVELS_DB:
                h = hits[key][lv]
                cells.append(f"{100 * h[0] / h[1]:.0f}% ({h[0]}/{h[1]})")
            f = fa[key]
            e = extra[key]
            print(f"| {mode} | {label} | " + " | ".join(cells) +
                  f" | {f[0] / f[1]:.0f} ({f[0]}) | {e[0] / e[1]:.0f} ({e[0]}) |")
    print(f"Время: {time.time() - t0:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())

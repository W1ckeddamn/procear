"""Оценка procear.detect на настоящей записи игры (leave-one-out).

    python python/tools/real_eval.py                       # mel и shot, образцы c03 c04 c24
    python python/tools/real_eval.py --features mel --samples c24 c02

Данные (в git не входят): samples/scene.wav (48000 Гц, 16 бит PCM) и
samples/labels.json с полем "shots" {имя: время атаки, с}.

Для каждого образца (имя выстрела из labels.json):
  * образец — 0.5 с записи, начиная за 0.05 с до этого выстрела;
  * Detector с этим образцом проходит всю запись (порог бесконечный,
    берутся оценки всех окон сетки 0.1 с);
  * окна, начало которых (плюс 0.05 с) ближе 1 с к выстрелу-образцу,
    обнуляются: образец не ищет сам себя;
  * для каждого порога окна объединяются так же, как в Detector (лучшее
    в пределах 1 с), и считаются:
      найдено — сколько из остальных выстрелов имеют объединённый пик в
        [-0.5, +0.7] с от своего времени (время пика + 0.05 с);
      ложные — пики вне таких интервалов вокруг всех размеченных выстрелов,
        в пересчёте на 120 с записи.
Неразмеченные выстрелы в записи тоже считаются ложными, так что ложные —
оценка сверху.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))
from procear import detect  # noqa: E402

RATE = detect.RATE
PRE = 0.05          # образец начинается за столько секунд до выстрела
SAMPLE_SECONDS = 0.5
MASK = 1.0          # окрестность образца, которая не оценивается
WIN = (-0.5, 0.7)   # выстрел найден, если пик в этом интервале от него


def merge(times, scores, threshold, merge_s=detect.MERGE_SECONDS):
    """Объединение пиков, как в Detector (без уточнения времени)."""
    best = None
    out = []
    for t, s in zip(times, scores):
        if best is not None and t - best[0] >= merge_s - 1e-9:
            out.append(best)
            best = None
        if s >= threshold and (best is None or s > best[1]):
            best = (t, s)
    if best is not None:
        out.append(best)
    return out


def near(peak_t, shot_t):
    d = peak_t + PRE - shot_t
    return WIN[0] <= d <= WIN[1]


def window_scores(audio, sample, features):
    d = detect.Detector(sample, float("inf"), features=features)
    d.feed(audio)
    d.flush()
    times = np.arange(len(d.scores)) * detect.EVAL_SECONDS
    return times, np.asarray(d.scores, np.float64)


def evaluate(times, scores, shots, name, thresholds, seconds):
    sc = scores.copy()
    sc[np.abs(times + PRE - shots[name]) <= MASK] = -1.0
    others = [k for k in shots if k != name]
    rows = []
    for th in thresholds:
        peaks = merge(times, sc, th)
        found = sum(any(near(p[0], shots[k]) for p in peaks) for k in others)
        fa = sum(not any(near(p[0], v) for v in shots.values()) for p in peaks)
        rows.append((th, found, len(others), fa * 120.0 / seconds))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wav", default=str(ROOT / "samples" / "scene.wav"))
    ap.add_argument("--labels", default=str(ROOT / "samples" / "labels.json"))
    ap.add_argument("--features", nargs="+", default=["mel", "shot"],
                    choices=detect.FEATURES)
    ap.add_argument("--samples", nargs="+", default=["c03", "c04", "c24"])
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[round(x, 2) for x in np.arange(0.40, 0.951, 0.05)])
    args = ap.parse_args(argv)

    shots = json.loads(Path(args.labels).read_text(encoding="utf-8"))["shots"]
    audio = detect.load_sample(args.wav)
    seconds = len(audio) / RATE
    print(f"Запись {seconds:.1f} с, размеченных выстрелов {len(shots)}.")
    summary = []
    for name in args.samples:
        i = int(round((shots[name] - PRE) * RATE))
        sample = audio[i:i + int(SAMPLE_SECONDS * RATE)]
        for feat in args.features:
            t0 = time.perf_counter()
            times, scores = window_scores(audio, sample, feat)
            rows = evaluate(times, scores, shots, name, args.thresholds, seconds)
            print(f"\nобразец {name}, признаки {feat} ({time.perf_counter() - t0:.1f} с)")
            print("| порог | найдено | ложные на 120 с |")
            print("|---|---|---|")
            for th, found, total, fa in rows:
                print(f"| {th:.2f} | {found}/{total} | {fa:.0f} |")
            full = [r for r in rows if r[1] == r[2]]
            summary.append((name, feat, full[-1] if full else None))
    print("\nИтог: самый высокий порог из списка, при котором найдены все остальные выстрелы")
    print("| образец | признаки | порог | ложные на 120 с |")
    print("|---|---|---|---|")
    for name, feat, r in summary:
        if r is None:
            print(f"| {name} | {feat} | — (не все найдены) | — |")
        else:
            print(f"| {name} | {feat} | {r[0]:.2f} | {r[3]:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())

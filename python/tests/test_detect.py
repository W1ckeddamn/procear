"""Тесты для procear.detect: python -m unittest discover -s python/tests -v"""

import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

# пакет из исходников (python/src), если он не установлен
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from procear import detect  # noqa: E402

RATE = 48000


def chirp(seconds=0.5, rate=RATE):
    """Затухающий двухтоновый чирп (тестовый «образец»)."""
    t = np.arange(int(seconds * rate)) / rate
    # мгновенная частота f0 + (f1 - f0) * t / seconds
    ph1 = 2 * np.pi * (800 * t + (1000 - 800) * t * t / (2 * seconds))
    ph2 = 2 * np.pi * (2000 * t + (2300 - 2000) * t * t / (2 * seconds))
    env = np.exp(-3.0 * t / seconds)
    return (0.4 * env * (np.sin(ph1) + 0.7 * np.sin(ph2))).astype(np.float32)


def other_tone(seconds=0.5, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    env = np.exp(-3.0 * t / seconds)
    return (0.4 * env * (np.sin(2 * np.pi * 4000 * t) + np.sin(2 * np.pi * 6100 * t))).astype(np.float32)


def noise(seconds, seed=1, level=0.02):
    rng = np.random.default_rng(seed)
    return (level * rng.standard_normal(int(seconds * RATE))).astype(np.float32)


def insert(stream, sound, at_seconds):
    out = stream.copy()
    i = int(round(at_seconds * RATE))
    out[i:i + len(sound)] += sound
    return out


def run(detector, stream, chunk=None):
    matches = []
    if chunk is None:
        matches += detector.feed(stream)
    else:
        pos = 0
        k = 0
        while pos < len(stream):
            n = chunk[k % len(chunk)]
            matches += detector.feed(stream[pos:pos + n])
            pos += n
            k += 1
    matches += detector.flush()
    return matches


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.sample = chirp()

    def test_found_within_50ms(self):
        # все сдвиги относительно сетки 100 мс с шагом 7 мс
        for at in [2.0 + k * 0.007 for k in range(15)] + [2.37]:
            with self.subTest(at=at):
                stream = insert(noise(5), self.sample, at)
                m = run(detect.Detector(self.sample, 0.7), stream)
                self.assertEqual(len(m), 1, m)
                self.assertLessEqual(abs(m[0][0] - at), 0.05 + 1e-9, m)
                self.assertGreaterEqual(m[0][1], 0.7)
                self.assertLessEqual(m[0][1], 1.0 + 1e-6)

    def test_absent_no_match(self):
        m = run(detect.Detector(self.sample, 0.7), noise(5))
        self.assertEqual(m, [])

    def test_silence_no_match(self):
        m = run(detect.Detector(self.sample, 0.7), np.zeros(5 * RATE, np.float32))
        self.assertEqual(m, [])

    def test_different_tone_no_match(self):
        stream = insert(noise(5), other_tone(), 2.0)
        m = run(detect.Detector(self.sample, 0.7), stream)
        self.assertEqual(m, [])

    def test_quieter_still_matches(self):
        stream = insert(noise(5, level=0.005), 0.3 * self.sample, 2.0)
        m = run(detect.Detector(self.sample, 0.7), stream)
        self.assertEqual(len(m), 1, m)
        self.assertLessEqual(abs(m[0][0] - 2.0), 0.05 + 1e-9)

    def test_two_insertions_3s_apart(self):
        stream = insert(insert(noise(8), self.sample, 1.5), self.sample, 4.5)
        m = run(detect.Detector(self.sample, 0.7), stream)
        self.assertEqual(len(m), 2, m)
        self.assertLessEqual(abs(m[0][0] - 1.5), 0.05 + 1e-9)
        self.assertLessEqual(abs(m[1][0] - 4.5), 0.05 + 1e-9)

    def test_two_insertions_half_second_apart_merged(self):
        stream = insert(insert(noise(6), self.sample, 2.0), self.sample, 2.5)
        m = run(detect.Detector(self.sample, 0.7), stream)
        self.assertEqual(len(m), 1, m)
        self.assertTrue(1.95 <= m[0][0] <= 2.55, m)

    def test_odd_chunks_same_result(self):
        stream = insert(insert(noise(8), self.sample, 1.23), self.sample, 5.0)
        whole = run(detect.Detector(self.sample, 0.7), stream)
        chunked = run(detect.Detector(self.sample, 0.7), stream, chunk=[1, 777, 4801, 13, 30001, 2])
        self.assertEqual(len(whole), 2)
        self.assertEqual(len(chunked), len(whole))
        for (t1, s1), (t2, s2) in zip(whole, chunked):
            self.assertAlmostEqual(t1, t2, places=9)
            self.assertAlmostEqual(s1, s2, places=4)

    def test_match_reported_before_flush_after_one_second(self):
        # Совпадение выдаётся, когда после лучшего окна прошла 1 с звука, без flush().
        stream = insert(noise(5), self.sample, 1.0)
        d = detect.Detector(self.sample, 0.7)
        m = d.feed(stream)
        self.assertEqual(len(m), 1, m)
        self.assertEqual(d.flush(), [])

    def test_times_count_from_first_sample(self):
        d = detect.Detector(self.sample, 0.7)
        d.feed(noise(3))
        m = d.feed(insert(noise(4, seed=2), self.sample, 1.0)) + d.flush()
        self.assertEqual(len(m), 1, m)
        self.assertLessEqual(abs(m[0][0] - 4.0), 0.05 + 1e-9)


class SimilarityTests(unittest.TestCase):
    def test_identical_is_one(self):
        s = detect.spectrogram(chirp())
        self.assertAlmostEqual(detect.similarity(s, s), 1.0, places=5)

    def test_scale_invariant(self):
        a = detect.spectrogram(chirp())
        b = detect.spectrogram(0.3 * chirp())
        self.assertAlmostEqual(detect.similarity(a, b), 1.0, places=5)

    def test_zero_is_zero(self):
        a = detect.spectrogram(chirp())
        self.assertEqual(detect.similarity(a, np.zeros_like(a)), 0.0)

    def test_spectrogram_shape(self):
        s = detect.spectrogram(np.zeros(1024 + 256 * 3, np.float32))
        self.assertEqual(s.shape, (4, 513))


class StereoDecoderTests(unittest.TestCase):
    def test_odd_split_gives_same_mono(self):
        frames = np.array([[0.5, -0.5], [1.0, 0.0], [0.25, 0.75], [-1.0, -1.0]], np.float32)
        raw = frames.astype("<f4").tobytes()
        dec = detect.StereoDecoder()
        out = [dec.feed(raw[:3]), dec.feed(raw[3:13]), dec.feed(raw[13:])]
        mono = np.concatenate(out)
        np.testing.assert_allclose(mono, [0.0, 0.5, 0.5, -1.0])
        self.assertEqual(dec.feed(b"").size, 0)
        self.assertEqual(out[0].size, 0)  # 3 байта — ещё ни одного целого кадра


class LoadSampleTests(unittest.TestCase):
    def write_wav(self, path, rate, width, channels, data):
        with wave.open(path, "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(width)
            w.setframerate(rate)
            w.writeframes(data)

    def test_loads_pcm16_stereo_as_mono(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.wav")
            pcm = np.array([[16384, 0], [-32767, -32767]] * 1000, "<i2")
            self.write_wav(p, 48000, 2, 2, pcm.tobytes())
            x = detect.load_sample(p)
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape, (2000,))
            self.assertAlmostEqual(float(x[0]), 0.25, places=3)
            self.assertAlmostEqual(float(x[1]), -1.0, places=3)

    def test_wrong_rate_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.wav")
            self.write_wav(p, 44100, 2, 1, b"\0\0" * 4000)
            with self.assertRaises(detect.SampleError) as cm:
                detect.load_sample(p)
            self.assertIn("48000", str(cm.exception))

    def test_wrong_width_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.wav")
            self.write_wav(p, 48000, 1, 1, b"\x80" * 4000)
            with self.assertRaises(detect.SampleError):
                detect.load_sample(p)

    def test_too_short_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.wav")
            self.write_wav(p, 48000, 2, 1, b"\0\0" * 100)
            with self.assertRaises(detect.SampleError):
                detect.load_sample(p)

    def test_missing_file_is_error(self):
        with self.assertRaises(detect.SampleError):
            detect.load_sample(os.path.join(tempfile.gettempdir(), "no-such-file-xyz.wav"))

    def test_calibration_file_errors_name_the_role(self):
        with self.assertRaises(detect.SampleError) as cm:
            detect.load_sample(os.path.join(tempfile.gettempdir(), "no-such-file-xyz.wav"),
                               role="calib")
        self.assertIn("калибровки", str(cm.exception))


def tone(seconds, freq=440.0, level=0.1, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class MelFeatureTests(unittest.TestCase):
    def test_filterbank_shape_and_no_empty_band(self):
        fb = detect.mel_filterbank()
        self.assertEqual(fb.shape, (64, 513))
        self.assertTrue(np.all(fb >= 0))
        self.assertTrue(np.all(fb.sum(axis=1) > 0))

    def test_log_mel_shape(self):
        m = detect.log_mel(np.zeros(1024 + 256 * 3, np.float32))
        self.assertEqual(m.shape, (4, 64))
        self.assertTrue(np.all(np.isfinite(m)))

    def test_log_mel_short_input_is_empty(self):
        self.assertEqual(detect.log_mel(np.zeros(100, np.float32)).shape, (0, 64))

    def test_log_mel_deterministic(self):
        x = noise(0.5, seed=7)
        np.testing.assert_array_equal(detect.log_mel(x), detect.log_mel(x.copy()))

    def test_log_mel_peak_band_follows_frequency(self):
        low = detect.log_mel(tone(0.2, 300)).mean(axis=0).argmax()
        high = detect.log_mel(tone(0.2, 5000)).mean(axis=0).argmax()
        self.assertLess(low, high)


class BackgroundTests(unittest.TestCase):
    def test_steady_tone_is_removed(self):
        lm = detect.log_mel(tone(2.0, 440))
        history, window = lm[:150], lm[150:]
        out = detect.subtract_background(window, history)
        self.assertEqual(out.shape, window.shape)
        # остаток — лишь дрожание боковых лепестков (единицы дБ против 20+ у вспышки)
        self.assertLess(float(out.max()), 3.0)
        self.assertLess(float(out.mean()), 0.2)

    def test_burst_over_tone_remains(self):
        x = tone(2.0, 440)
        x[int(1.5 * RATE):int(1.6 * RATE)] += noise(0.1, seed=3, level=0.3)
        lm = detect.log_mel(x)
        out = detect.subtract_background(lm[150:], lm[:150])
        self.assertGreater(float(out.max()), 20.0)

    def test_never_negative(self):
        lm = detect.log_mel(noise(1.0, seed=4))
        out = detect.subtract_background(lm[100:], lm[:100] + 30.0)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertEqual(float(out.max()), 0.0)

    def test_without_history_uses_window_floor(self):
        lm = detect.log_mel(chirp())
        out = detect.subtract_background(lm, None)
        self.assertEqual(out.shape, lm.shape)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertGreater(float(out.max()), 0.0)


class CalibrationTests(unittest.TestCase):
    def test_rule(self):
        self.assertAlmostEqual(detect.calibrated_threshold([0.3, 0.5, 0.1]), 0.55)

    def test_capped_at_099(self):
        self.assertAlmostEqual(detect.calibrated_threshold([0.97]), 0.99)

    def test_empty_is_error(self):
        with self.assertRaises(ValueError):
            detect.calibrated_threshold([])

    def test_never_below_max_negative_score(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            scores = rng.uniform(0.0, 0.99, size=rng.integers(1, 50))
            self.assertGreaterEqual(detect.calibrated_threshold(scores), scores.max())

    def test_calibrated_threshold_gives_no_match_on_same_audio(self):
        sample = chirp()
        bg = noise(6, seed=9)
        for features in ("legacy", "mel"):
            with self.subTest(features=features):
                th = detect.calibrate(sample, bg, features)
                self.assertEqual(run(detect.Detector(sample, th, features=features), bg), [])


class FeatureModeTests(unittest.TestCase):
    def setUp(self):
        self.sample = chirp()

    def test_legacy_is_default_and_unchanged(self):
        stream = insert(insert(noise(8), self.sample, 1.23), self.sample, 5.0)
        a = run(detect.Detector(self.sample, 0.7), stream)
        b = run(detect.Detector(self.sample, 0.7, features="legacy"), stream)
        self.assertEqual(a, b)
        # оценка legacy — косинус модулей STFT окна и образца, как раньше
        d = detect.Detector(self.sample, 2.0, features="legacy")
        run(d, stream)
        i = int(round(1.2 * RATE))
        win = stream[i:i + len(self.sample)]
        want = detect.similarity(detect.spectrogram(win), detect.spectrogram(self.sample))
        self.assertAlmostEqual(d.scores[12], want, places=6)

    def test_unknown_mode_is_error(self):
        with self.assertRaises(ValueError):
            detect.Detector(self.sample, 0.7, features="mfcc")

    def test_mel_found_within_50ms(self):
        for at in (2.0, 2.037, 2.37):
            with self.subTest(at=at):
                stream = insert(noise(5), self.sample, at)
                m = run(detect.Detector(self.sample, 0.5, features="mel"), stream)
                self.assertEqual(len(m), 1, m)
                self.assertLessEqual(abs(m[0][0] - at), 0.05 + 1e-9, m)

    def test_mel_absent_and_silence_no_match(self):
        for stream in (noise(5), np.zeros(5 * RATE, np.float32)):
            m = run(detect.Detector(self.sample, 0.5, features="mel"), stream)
            self.assertEqual(m, [])

    def test_mel_odd_chunks_same_result(self):
        stream = insert(insert(noise(8), self.sample, 1.23), self.sample, 5.0)
        whole = run(detect.Detector(self.sample, 0.5, features="mel"), stream)
        chunked = run(detect.Detector(self.sample, 0.5, features="mel"), stream,
                      chunk=[1, 777, 4801, 13, 30001, 2])
        self.assertEqual(len(whole), 2)
        self.assertEqual(len(chunked), 2)
        for (t1, s1), (t2, s2) in zip(whole, chunked):
            self.assertAlmostEqual(t1, t2, places=9)
            self.assertAlmostEqual(s1, s2, places=4)

    def test_mel_ignores_steady_tone_background(self):
        # громкий постоянный тон прямо на частотах образца: legacy тонет в нём,
        # mel вычитает фон
        bg = tone(6, 900, level=0.3) + tone(6, 2100, level=0.2)
        stream = insert(bg, 0.3 * self.sample, 3.0)
        i = int(round(3.0 * RATE / 4800))
        scores = {}
        for features in ("legacy", "mel"):
            d = detect.Detector(self.sample, 2.0, features=features)
            run(d, stream)
            scores[features] = (d.scores[i], max(d.scores[:i - 5]))
        # у mel отрыв настоящего окна от фона больше
        self.assertGreater(scores["mel"][0] - scores["mel"][1],
                           scores["legacy"][0] - scores["legacy"][1])


def click(seconds=0.4, rate=RATE, seed=7):
    """Резкий шумовой «щелчок» с быстрым затуханием (синтетический выстрел)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    return (0.5 * rng.standard_normal(len(t)) * np.exp(-t / 0.05)).astype(np.float32)


class OnsetTests(unittest.TestCase):
    def test_frame_energy_db_sums_band_power(self):
        lm = np.array([[0.0, 0.0], [10.0, -100.0], [-100.0, -100.0]])
        e = detect.frame_energy_db(lm)
        self.assertAlmostEqual(e[0], 10 * np.log10(2.0), places=6)
        self.assertAlmostEqual(e[1], 10.0, places=4)
        self.assertLess(e[2], -90.0)
        self.assertEqual(detect.frame_energy_db(np.zeros((0, 64))).shape, (0,))

    def test_rise_of_step_and_flat(self):
        e = np.r_[np.zeros(50), np.full(10, 30.0)]
        r = detect.onset_rise(e)
        self.assertAlmostEqual(r[50], 30.0, places=6)   # ступенька: +30 дБ
        self.assertTrue(np.all(np.abs(r[detect.ONSET_MIN_HIST + detect.ONSET_GAP:50]) < 1e-6))
        # через ONSET_GAP кадров ступенька попадает в историю: рост меньше
        self.assertLess(r[50 + detect.ONSET_GAP + 5], 30.0)

    def test_rise_needs_history(self):
        e = np.full(40, 20.0)
        e[5] = 60.0
        r = detect.onset_rise(e)
        self.assertEqual(r[5], 0.0)  # меньше ONSET_MIN_HIST кадров истории
        # valid_from: кадры до него историей не считаются
        e2 = np.r_[np.full(20, 40.0), np.full(20, 0.0)]
        e2[35] = 25.0
        self.assertLess(detect.onset_rise(e2, [35])[0], 10.0)
        self.assertAlmostEqual(detect.onset_rise(e2, [35], valid_from=20)[0], 25.0, places=6)

    def test_rise_selected_frames(self):
        rng = np.random.default_rng(3)
        e = rng.normal(0, 5, 100)
        full = detect.onset_rise(e)
        part = detect.onset_rise(e, [40, 77, 99])
        np.testing.assert_allclose(part, full[[40, 77, 99]])

    def test_gate(self):
        self.assertEqual(detect.onset_gate(0.0), 0.0)
        self.assertEqual(detect.onset_gate(detect.ONSET_LO_DB), 0.0)
        self.assertEqual(detect.onset_gate(detect.ONSET_HI_DB), 1.0)
        self.assertEqual(detect.onset_gate(100.0), 1.0)
        mid = (detect.ONSET_LO_DB + detect.ONSET_HI_DB) / 2
        self.assertAlmostEqual(detect.onset_gate(mid), 0.5)

    def test_sample_onset_frame(self):
        c = click()
        self.assertEqual(detect.sample_onset_frame(detect.log_mel(c)), 0)
        lead = np.r_[noise(0.05, level=0.001), c]  # 0.05 с тихо, потом щелчок
        f = detect.sample_onset_frame(detect.log_mel(lead))
        self.assertLessEqual(abs(f - 0.05 * RATE / detect.HOP), 4)
        # более тихий щелчок в хвосте образца атакой не считается
        tail = np.r_[lead, noise(0.3, level=0.001), 0.2 * click(0.1, seed=9)]
        self.assertEqual(detect.sample_onset_frame(detect.log_mel(tail)), f)

    def test_shot_features_are_sqrt_of_excess(self):
        lm = detect.log_mel(np.r_[tone(0.5, 900), tone(0.3, 900) + click(0.3)])
        want = np.sqrt(detect.subtract_background(lm, None))
        np.testing.assert_allclose(detect.shot_features(lm, None), want)
        self.assertTrue(np.all(detect.shot_features(lm, None) >= 0))


class ShotModeTests(unittest.TestCase):
    def setUp(self):
        self.sample = click()

    def test_found_within_50ms(self):
        for at in (2.0, 2.037, 2.37):
            with self.subTest(at=at):
                stream = insert(noise(5), self.sample, at)
                m = run(detect.Detector(self.sample, 0.5, features="shot"), stream)
                self.assertEqual(len(m), 1, m)
                self.assertLessEqual(abs(m[0][0] - at), 0.05 + 1e-9, m)

    def test_absent_and_silence_no_match(self):
        for stream in (noise(5), np.zeros(5 * RATE, np.float32)):
            m = run(detect.Detector(self.sample, 0.5, features="shot"), stream)
            self.assertEqual(m, [])

    def test_slow_fade_in_is_gated(self):
        # тот же звук, но без резкой атаки (нарастает 0.3 с): mel его находит,
        # shot — нет
        n = len(self.sample)
        steady = (0.3 * np.random.default_rng(5).standard_normal(n)).astype(np.float32)
        ramp = np.minimum(1.0, np.arange(n) / (0.3 * RATE)).astype(np.float32)
        slow = steady * ramp
        stream = insert(noise(5), slow, 2.0)
        mel = detect.Detector(self.sample, 2.0, features="mel")
        shot = detect.Detector(self.sample, 2.0, features="shot")
        run(mel, stream)
        run(shot, stream)
        self.assertLess(max(shot.scores), 0.5 * max(mel.scores))
        sharp = insert(noise(5), self.sample, 2.0)
        d = detect.Detector(self.sample, 2.0, features="shot")
        run(d, sharp)
        self.assertGreater(max(d.scores), 0.8)

    def test_odd_chunks_same_result(self):
        stream = insert(insert(noise(8), self.sample, 1.23), self.sample, 5.0)
        whole = run(detect.Detector(self.sample, 0.5, features="shot"), stream)
        chunked = run(detect.Detector(self.sample, 0.5, features="shot"), stream,
                      chunk=[1, 777, 4801, 13, 30001, 2])
        self.assertEqual(len(whole), 2)
        self.assertEqual(len(chunked), 2)
        for (t1, s1), (t2, s2) in zip(whole, chunked):
            self.assertAlmostEqual(t1, t2, places=9)
            self.assertAlmostEqual(s1, s2, places=4)

    def test_cli_accepts_shot(self):
        self.assertIn("shot", detect.FEATURES)
        self.assertEqual(detect.DEFAULT_FEATURES, "mel")


class ScoreRecordingTests(unittest.TestCase):
    def test_threshold_switch_ignores_earlier_windows(self):
        sample = chirp()
        stream = insert(noise(6), sample, 1.0)
        d = detect.Detector(sample, 2.0)
        m = d.feed(stream[:3 * RATE])
        d.set_threshold(0.5)  # окна, закончившиеся до этого момента, не выдаются
        m += d.feed(stream[3 * RATE:]) + d.flush()
        self.assertEqual(m, [])


if __name__ == "__main__":
    unittest.main()

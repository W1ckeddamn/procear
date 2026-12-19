# procear

[English](README.md) · **[Русский](README.ru.md)**

**Capture the audio of a single Windows application, not the whole system mix.**

procear is a command-line tool built on WASAPI process loopback. It needs Windows 11 (build 20348 or newer). No drivers or virtual audio cables are required. Audio can be saved to a WAV file or streamed as raw PCM to `stdout` for analysis, for example in Python.

On top of the capture tool there is a small Python package with a ready-made command:

| Command | What it does |
|---|---|
| [`procear-detect`](#sound-detection-procear-detect) | Prints a line whenever a given sample (a gunshot, a ding) is heard in the app's audio. |

**Contents:** [Install](#install) · [Commands](#commands) · [Level meter](#level-meter) · [`--stdout` mode](#--stdout-mode) · [Python](#using-from-python) · [Detection](#sound-detection-procear-detect) · [Rust library](#using-as-a-library-rust) · [Limitations](#limitations)

## Install

**Prebuilt `.exe` (no Rust needed).** Download `procear-<version>-windows-x64.zip` from the [Releases](https://github.com/W1ckeddamn/procear/releases) page, unpack it and run `procear.exe`. A `.sha256` file next to it lets you verify the checksum. The Python package looks for the tool on `PATH` or in the `PROCEAR_EXE` environment variable: put `procear.exe` in a folder on `PATH`, or set `PROCEAR_EXE=C:\path\procear.exe`.

**From source:**

```powershell
cargo build --release
```

The executable is `target\release\procear.exe`.

## Commands

### `list [filter]`

Lists running processes with their PIDs, grouped by name (`name: pid, pid, ...`). The optional `filter` is a case-insensitive substring of the process name. If nothing matches, it prints "Ничего не найдено." (nothing found).

```powershell
procear list chrome
```

### `record <target> [flags]`

`<target>` is a PID or a process name (for example `chrome`; case and `.exe` do not matter). If several processes share the name (Chrome, Discord, Electron), the root of the process tree is chosen and the audio of the application together with its child processes is captured. A number that matches an existing PID is treated as a PID.

| Flag | Meaning |
|---|---|
| `-o`, `--output <file>` | WAV file. Default `capture.wav`. Cannot be combined with `--stdout` or `--no-file`. |
| `-d`, `--duration <seconds>` | Stop after N seconds (positive, fractions allowed). Without it, recording runs until Ctrl+C. |
| `--exclude` | Invert: capture everything except the given application. |
| `--no-file` | Level meter only, no file. Cannot be combined with `--stdout`, `-o` or `--pcm16`. |
| `--stdout` | Raw PCM to `stdout` (format [below](#--stdout-mode)). Cannot be combined with `-o`, `--no-file` or `--pcm16`. |
| `--pcm16` | Write a 16-bit PCM WAV (plain PCM header) instead of float32. Values are clamped to [-1, 1] and rounded; -1.0 becomes -32767. Cannot be combined with `--stdout` or `--no-file`. Has no effect on `--stdout`, which is always float32. |

Examples:

```powershell
# 5 seconds of Chrome audio into test.wav
procear record chrome -d 5 -o test.wav

# by PID, until Ctrl+C, into capture.wav
procear record 12345

# everything except Chrome
procear record chrome --exclude -d 10 -o without_chrome.wav

# just watch the level, save nothing
procear record chrome --no-file -d 10

# 16-bit WAV that Python's standard `wave` module can read
procear record chrome -d 5 -o test16.wav --pcm16

# raw stream into a file
procear record chrome --stdout -d 3 > raw.bin
```

Recording stops on Ctrl+C or when `-d` elapses, and the WAV file is closed properly. At the end a summary is printed: `Записано N.N с, пик N.N дБ` (recorded N.N s, peak N.N dB). The time is the duration of audio actually recorded (frames / 48000), not the program's run time. The summary goes to `stdout`, or to `stderr` with `--stdout`.

> Console messages of the tool are in Russian.

## Level meter

While recording, about every 200 ms a status line is refreshed on `stderr` with the elapsed time, peak and RMS in dB, and a bar. With `-d 10`:

```text
[ 3.2/10.0 с] пик   -18.3 дБ [#####################.........]  RMS   -24.1 дБ
```

Without `-d` the time has no limit: `[ 3.2 с]`. This time is wall-clock time since the start of recording, so it can differ slightly from the duration in the final summary.

## Silence

Silence is not an error. If the application plays nothing, recording continues, the file stays valid, and if the peak is not above -120 dB the summary gets a "— тишина" (silence) suffix. The exit code is 0. Errors exit with code 1.

## `--stdout` mode

Only audio data is written to `stdout`, with no headers:

- raw PCM, float32 little-endian;
- 48000 Hz, 2 channels, interleaved (L, R, L, R, ...), i.e. 8 bytes per frame;
- all text (messages, meter, summary, errors) goes to `stderr`.

If the reading side closes the pipe, recording ends cleanly.

### Reading from Python

```python
import subprocess, numpy as np
p = subprocess.Popen(["target/release/procear.exe", "record", "chrome", "--stdout"], stdout=subprocess.PIPE)
while True:
    data = p.stdout.read(48000 * 8 // 10)          # 0.1 s = 4800 frames * 8 bytes
    if not data: break
    block = np.frombuffer(data, np.float32).reshape(-1, 2)  # (frames, 2 channels)
    print(float(np.abs(block).max()))
```

## Using from Python

The `procear` package (the `python/` folder) launches the tool and hands back audio as numpy arrays. It needs Python 3.9+ and `numpy`. Install from the repository root:

```powershell
pip install ./python
```

Example: 3 seconds of Explorer audio in 0.1 s blocks.

```python
import numpy as np
import procear

with procear.capture("explorer", duration=3) as cap:
    for block in cap.blocks(4800):        # float32, shape (4800, 2), 48000 Hz
        peak = float(np.abs(block).max())
        print(f"{len(block)} frames, peak {20 * np.log10(max(peak, 1e-6)):6.1f} dB")
print("procear exit code:", cap.returncode)
```

- `procear.capture(app, exclude=False, exe=None, *, duration=None, verbose=False)` runs `procear record <app> --stdout` (adding `--exclude` for `exclude=True` and `--duration` for `duration`) and returns a `Capture`. Without `duration`, capture runs until stopped.
- `Capture.blocks(frames=2048)` yields float32 arrays of shape `(frames, 2)`; only the last block can be shorter, when the stream ends. `Capture.read(frames)` returns one such block, and an empty `(0, 2)` array after the end of the stream.
- If the tool exits with an error (for example the process was not found), reading raises `procear.ProcearError` with its message: `procear завершился с кодом 1:` followed by the error text. `Capture.stderr_text` holds the tool's latest messages, `Capture.returncode` its exit code.
- Leaving the `with` block (including on an exception or Ctrl+C) and `close()` stop the tool: first the pipe is closed, then, if it has not exited within 3 s, the process is killed.
- If the calling program has no console of its own (`pythonw`, some Jupyter setups), Windows opens a separate console window for `procear.exe`: the package starts the tool without flags that hide the window.
- The tool is located by `procear.find_exe(explicit=None)` in this order: the `exe` argument, the `PROCEAR_EXE` environment variable, `procear` on `PATH`, `target\release\procear.exe` in the repository root (only when the package runs from source). Otherwise `ProcearError` is raised.

Without installing, the package can be run from the repository root by adding `python\src` to the module search path (PowerShell):

```powershell
$env:PYTHONPATH = "python\src"
python -m procear.detect --help
```

Package tests: `python -m unittest discover -s python/tests -v` (they use a fake tool; the test with the real one runs only if `target\release\procear.exe` is built).

## Sound detection: `procear-detect`

`procear-detect` (also `python -m procear.detect`) listens to one application through `procear.capture` and prints a line every time a given sample is heard (for example a gunshot over game music). It is installed together with the package (see above).

1. Record a sample: only the sound you need, with as little silence around it as possible (use `--pcm16`, 48000 Hz):
   ```powershell
   procear record chrome -d 3 --pcm16 -o ding.wav
   ```
2. Start the search:
   ```powershell
   procear-detect --app chrome --sample ding.wav --threshold 0.7
   ```
3. On a match, it prints the time since listening started and a score from 0 to 1:
   ```text
   [12.34 с] СОВПАЛО  score=0.93
   ```

Flags: `--app` (process name or PID; required except in the "`--calibrate-wav` only" mode), `--sample` (required), `--threshold` (default 0.7; if given, calibration is skipped), `--features mel|shot|legacy` (default `mel`), `--calibrate SECONDS`, `--calibrate-wav FILE`, `--exe` (by default the tool is located as in `procear.find_exe`: `PROCEAR_EXE`, `PATH`, `target\release\procear.exe` in the repository), `--verbose` (show the tool's meter and messages; hidden otherwise). Stop with Ctrl+C. If the tool exits right away with an error (for example the process is not found), the script prints its message and exits with code 1.

<details>
<summary><b>How it works</b></summary>

The last stretch of audio, as long as the sample, is compared with the sample (cosine similarity of features) about every 100 ms, so loudness does not matter.

- **`mel`** (default): a log-mel spectrogram (64 bands, dB). From each band a background is subtracted: the median of that band over about 1 s of audio before the window. What remains is only what is louder than the steady background, such as music.
- **`shot`** (for sharp sounds such as gunshots): like `mel`, but takes the square root of the excess over the background, and multiplies the score by an "attack gate": how much the overall loudness at the start of the sound rose above the average loudness of the ~190 ms before it (0 for a rise up to 8 dB, 1 from 20 dB). A sound without a sharp attack gets a low score.
- **`legacy`**: the spectrogram magnitude without background subtraction (as in the earlier version; music "smears" the score).

Matches closer than 1 s to each other are merged into one (with the best score), so the line appears roughly the sample length plus 1 s after the sound starts. The time in the line is the start of the sound, not the moment of printing.

</details>

Choosing a threshold by hand: start with 0.7. If a sound is missed, lower it (0.6, 0.5); if it fires on foreign sounds, raise it (0.8, 0.9). The score in the match line shows how much headroom the real hits have. A short sample without silence at the edges gives cleaner scores.

### Automatic threshold: `--calibrate`

```powershell
procear-detect --app game --sample shot.wav --calibrate 30
procear-detect --sample shot.wav --calibrate-wav music.wav
```

`--calibrate 30`: for the first 30 s the script only listens (the sample must not sound during this time), then sets the threshold to `min(0.99, max score + 0.05)`, prints it, and continues searching as usual. `--calibrate-wav FILE` applies the same rule to a recording without the sample (WAV 48000 Hz, `--pcm16`); without `--app` it only prints the threshold, with `--app` it starts searching with it right away. An explicit `--threshold` cancels calibration. Calibration only sees what played during those seconds: a short or unrepresentative stretch gives a threshold that is too low (see the benchmark below), so calibrate on a minute or two of typical game audio.

### Accuracy benchmark: `python/tools/bench.py`

`python python/tools/bench.py` (numpy only, about 100 s; `--songs 1` takes about 35 s) synthesizes a gunshot (a noise burst with fast decay plus a low thump) and music (rhythmic chords plus a kick drum) for 3 "songs", mixes in shots every 2.5–4 s at a shot-to-music ratio of −10…+5 dB (by RMS), and measures recall (a match within 100 ms of a shot) and false alarms per hour over 15 minutes of music without shots. Calibration uses a separate 30 s of the same song. The shot in the stream is the same waveform as the sample.

Results (seed 2026; the `mel` features were not tuned, this is the first version; seed 1 was used only for debugging and is not in the table):

| features | threshold | −10 dB | −5 dB | 0 dB | +5 dB | false/h (music) | extra/h (stream with shots) |
|---|---|---|---|---|---|---|---|
| legacy | 0.7 | 7% (4/54) | 9% (5/53) | 31% (17/55) | 49% (25/51) | 24 | 5 |
| legacy | calibrated 0.73/0.73/0.74 | 4% (2/54) | 6% (3/53) | 24% (13/55) | 37% (19/51) | 0 | 0 |
| mel | 0.7 | 98% (53/54) | 100% (53/53) | 100% (55/55) | 100% (51/51) | 0 | 0 |
| mel | calibrated 0.56/0.62/0.62 | 100% (54/54) | 100% (53/53) | 100% (55/55) | 100% (51/51) | 8 | 20 |

Conclusions: against a musical background `mel` finds almost every shot where `legacy` misses most of them, so `mel` became the default. Calibration over 30 s gave `mel` a threshold below the maximum score over 5 min of the same music, hence the false alarms (8 and 20 per hour); the fixed threshold 0.7 did better in this benchmark. For `legacy`, calibration raised the threshold above 0.7 and reduced recall. The benchmark is synthetic: real game music, effects and variations of the shot sound may give different numbers.

### Check on a game recording: `python/tools/real_eval.py`

A 120 s recording of Counter-Strike 2 (a single recording, not included in the repository), with shots marked by ear: 5 of them (one with an imprecise time), and another 35 sharp sounds marked "not a shot"; the rest of the recording is unmarked. The sample is 0.5 s from one shot, the search runs over the whole recording (±1 s around the sample is excluded), and the script counts how many of the other 4 shots are found and how many false alarms occur in 120 s (unmarked shots also count as false, so this is an upper bound). The `shot` features were tuned on samples c24 and c03; c04 and c02 are a held-out check (on c04 the first version of the attack search in the sample made a mistake and was fixed afterwards, so c04 is not entirely held out). The highest threshold (step 0.01) at which all 4 other shots are found:

| sample | `mel`: threshold, false/120 s | `shot`: threshold, false/120 s |
|---|---|---|
| c24 (tuning) | 0.32, 59 | 0.73, 18 |
| c03 (tuning) | 0.58, 44 | 0.68, 24 |
| c04 (held out) | 0.70, 33 | 0.69, 24 |
| c02 (held out) | 0.47, 53 | 0.72, 21 |

With a single threshold of 0.65, `shot` finds 4/4 for all four samples with 22–26 false alarms per 120 s; `mel` has no such common threshold (at 0.45, c24 finds 3/4 with 55–63 false alarms). So `shot` roughly halves false alarms at the same recall, but there are still many of them (about 10 per minute), and 5 shots from one recording of one game are too few to claim more. Also, on the synthetic benchmark above `shot` at threshold 0.7 finds only 26%, 23%, 53% and 84% of shots at −10, −5, 0 and +5 dB (`mel` finds 98–100%): a shot quieter than the music barely raises the overall loudness, and the attack gate rejects it. That is why `mel` stays the default; `--features shot --threshold 0.65` is worth trying when the shots are clearly louder than the rest of the game audio.

## Using as a library (Rust)

The crate is not published on crates.io, so the dependency is taken from git. Without `default-features = false`, the tool's dependencies (`clap`, `ctrlc`, `hound`) are built together with the library; the `wav` feature enables only `hound`.

```toml
[dependencies]
procear = { git = "https://github.com/W1ckeddamn/procear", default-features = false }
```

Example (the same as `examples/levels.rs`): the application's level every 0.5 s for 5 s.

```rust
use std::time::{Duration, Instant};

use procear::{Capture, CaptureConfig, Meter, resolve_pid, to_db};

fn main() -> Result<(), procear::Error> {
    let target = std::env::args().nth(1).unwrap_or_else(|| "chrome".to_string());
    let pid = resolve_pid(&target)?;
    let mut cap = Capture::start(CaptureConfig { pid, exclude: false })?;
    let mut meter = Meter::new();
    let start = Instant::now();
    let mut next = Duration::from_millis(500);
    while next <= Duration::from_secs(5) {
        // Waits up to 100 ms (may return earlier); empty = no complete frame was ready.
        meter.push(&cap.read(100)?);
        if start.elapsed() >= next {
            let (peak, rms) = meter.take();
            println!("peak {:6.1} dB, RMS {:6.1} dB", to_db(peak), to_db(rms));
            next += Duration::from_millis(500);
        }
    }
    cap.stop()
}
```

- `Capture::read(timeout_ms)` returns the accumulated audio: float32, 48000 Hz (`SAMPLE_RATE`), 2 channels (`CHANNELS`) interleaved (L, R, L, R, ...), whole frames only. If there is no whole frame, it waits up to `timeout_ms` ms. An empty `Vec` means no whole frame was found (silence is not an error); it can also return before `timeout_ms`, so measure time with a clock (`Instant`), not by the number of calls.
- `Meter::push` takes interleaved samples; peak and RMS are computed over all channels together. `take()` returns the linear `(peak, rms)` and resets the counter.
- `CaptureConfig { pid, exclude: true }` captures everything except the process. Child processes are included in the capture.
- Capture stops with `stop()` or when the `Capture` is dropped.
- Also available: `list_processes(filter)`, `f32_to_i16`, `bar`. Errors (`procear::Error`) carry Russian text, like the tool.
- **Single thread.** `Capture::start` initializes COM (MTA) on the current thread, so a `Capture` must be created and used on one thread: the type is neither `Send` nor `Sync`. If COM is already initialized on the thread in STA mode, `start` returns an error.

A second example, `examples/capture_to_wav.rs` (needs the `wav` feature), writes an application's audio to a WAV file: `cargo run --example capture_to_wav -- chrome 5 out.wav`.

## Limitations

- Windows 11 only (build 20348+): on older systems capture fails to initialize.
- By default the WAV is written by the `hound` library as float (32-bit) in `WAVE_FORMAT_EXTENSIBLE` format; reading it needs `soundfile` or `scipy.io.wavfile`. For Python's standard `wave` module, record with `--pcm16`.
- One application at a time (or everything except one); capturing several applications at once is not supported.
- The Rust tool itself does no analysis or recognition; sound detection lives in the Python package.

# procear (Python)

> **Requires the `procear.exe` tool** (Windows 11 only). pip does not install it: download the archive from the [Releases](https://github.com/W1ckeddamn/procear/releases) page, put `procear.exe` in a folder on `PATH`, or set the `PROCEAR_EXE` environment variable.
> *По-русски:* пакет запускает отдельную утилиту `procear.exe` (Windows 11), pip её не ставит. Скачайте её со страницы Releases и положите в `PATH` или задайте `PROCEAR_EXE`.

The audio of a single Windows 11 application as numpy arrays. The package runs `procear.exe` (`procear record <app> --stdout`) and reads its stream: float32, 48000 Hz, 2 channels.

```python
import procear

with procear.capture("chrome") as cap:
    for block in cap.blocks(4800):      # (4800, 2) float32 = 0.1 s
        print(float(abs(block).max()))
```

The tool is located in this order: the `exe` argument, the `PROCEAR_EXE` environment variable, `procear` on `PATH`, `target\release\procear.exe` in the repository root (when the package runs from source).

## Commands

| Command | What it does |
|---|---|
| `procear-detect` (or `python -m procear.detect`) | Prints a line when a given sample is heard in the application's audio. |

Full documentation is in the [repository README](https://github.com/W1ckeddamn/procear#readme).

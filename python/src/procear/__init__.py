"""procear: звук одного приложения Windows в numpy.

    import procear
    with procear.capture("chrome") as cap:
        for block in cap.blocks(4800):   # float32 (4800, 2), 48000 Гц
            print(abs(block).max())

Обёртка над утилитой procear.exe (`procear record <app> --stdout`).
Поиск образца в звуке — модуль procear.detect (команда procear-detect).
"""

from ._capture import (CHANNELS, RATE, Capture, FrameBuffer, ProcearError,
                       capture, find_exe)

__version__ = "0.2.0"

__all__ = ["CHANNELS", "RATE", "Capture", "FrameBuffer", "ProcearError",
           "capture", "find_exe", "__version__"]

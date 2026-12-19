"""Поддельный procear для тестов (запускается через .cmd, см. test_capture.py).

Поведение задаётся переменными окружения:
  FAKE_PROCEAR_LOG     — файл, куда записать JSON {"argv": [...], "pid": N}
  FAKE_PROCEAR_STDERR  — текст для stderr (UTF-8) в самом начале
  FAKE_PROCEAR_DATA    — файл с байтами, которые надо отдать в stdout
  FAKE_PROCEAR_CHUNKS  — размеры кусков записи через запятую (по кругу), по умолчанию всё сразу
  FAKE_PROCEAR_FOREVER — "1": после данных писать нули, пока канал не закроют
  FAKE_PROCEAR_EXIT    — код выхода (по умолчанию 0)
"""

import json
import os
import sys
import time


def main() -> int:
    env = os.environ
    if env.get("FAKE_PROCEAR_LOG"):
        with open(env["FAKE_PROCEAR_LOG"], "w", encoding="utf-8") as f:
            json.dump({"argv": sys.argv[1:], "pid": os.getpid()}, f)
    if env.get("FAKE_PROCEAR_STDERR"):
        sys.stderr.buffer.write(env["FAKE_PROCEAR_STDERR"].encode("utf-8"))
        sys.stderr.buffer.flush()
    out = sys.stdout.buffer
    data = b""
    if env.get("FAKE_PROCEAR_DATA"):
        with open(env["FAKE_PROCEAR_DATA"], "rb") as f:
            data = f.read()
    chunks = [int(c) for c in env.get("FAKE_PROCEAR_CHUNKS", "").split(",") if c]
    try:
        pos = 0
        k = 0
        while pos < len(data):
            n = chunks[k % len(chunks)] if chunks else len(data)
            out.write(data[pos:pos + n])
            out.flush()
            pos += n
            k += 1
            if chunks:
                time.sleep(0.005)
        if env.get("FAKE_PROCEAR_FOREVER") == "1":
            zeros = bytes(3840)  # 480 кадров = 10 мс
            while True:
                out.write(zeros)
                out.flush()
                time.sleep(0.01)
    except OSError:  # читатель закрыл канал: выходим, как настоящая утилита
        return 0
    return int(env.get("FAKE_PROCEAR_EXIT", "0"))


if __name__ == "__main__":
    code = main()
    try:
        sys.stdout.flush()
    except OSError:
        pass
    os._exit(code)

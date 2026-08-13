#!/usr/bin/env python3
"""
Скачивает тестовый сплит Golos (Sber, русский, без токена) и вырезает N
коротких сэмплов с эталонным текстом для scripts/eval_wer.py.

Тот же parquet и тот же паттерн загрузки, что в scripts/build_cohort.py —
переиспользуется, а не изобретается заново.

    python scripts/fetch_golos_sample.py            # 100 сэмплов по умолчанию
    python scripts/fetch_golos_sample.py --count 200
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

GOLOS_PARQUET_URL = (
    "https://huggingface.co/datasets/bond005/sberdevices_golos_10h_crowd/"
    "resolve/main/data/test-00000-of-00003-cad0cfaddbc8fa71.parquet"
)
RATE = 16000


def _write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes((audio * 32768.0).astype(np.int16).tobytes())


def _read_wav_bytes(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw)) as wf:
        assert wf.getframerate() == RATE
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out", default="./output/_golos_eval/samples")
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("Нужен pyarrow: pip install pyarrow (только для этого скрипта, "
              "в requirements.txt агента не входит)", file=sys.stderr)
        return 1

    tmp_parquet = Path("./output/_golos_eval/cohort_source.parquet")
    tmp_parquet.parent.mkdir(parents=True, exist_ok=True)
    if not tmp_parquet.is_file():
        print(f"Скачиваю {GOLOS_PARQUET_URL} (~380 МБ, один раз)...")
        urllib.request.urlretrieve(GOLOS_PARQUET_URL, tmp_parquet)

    print("Читаю parquet...")
    table = pq.read_table(tmp_parquet).to_pylist()
    print(f"Строк в сплите: {len(table)}; беру {args.count} с достаточной длительностью и текстом.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("golos_*.wav"):
        old.unlink()

    refs: dict[str, str] = {}
    for row in table:
        if len(refs) >= args.count:
            break
        text = (row["transcription"] or "").strip()
        if not text:
            continue
        audio = _read_wav_bytes(row["audio"]["bytes"])
        duration = len(audio) / RATE
        if not (1.0 <= duration <= 10.0):
            continue
        name = f"golos_{len(refs):03d}.wav"
        _write_wav(out_dir / name, audio)
        refs[name] = text

    if len(refs) < args.count:
        print(f"Предупреждение: набралось только {len(refs)} из {args.count} — "
              "в сплите не хватило подходящих клипов.", file=sys.stderr)

    (out_dir / "reference.json").write_text(
        json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово: {out_dir} ({len(refs)} сэмплов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

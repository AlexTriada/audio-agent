#!/usr/bin/env python3
"""
Строит когорту эмбеддингов посторонних голосов для AS-Norm (src/asnorm.py).

Источник — тестовый сплит Golos (Sber, русский, без токена, тот же датасет,
что уже использовался для WER в этой сессии — см. output/_golos_eval). Это
НЕ курируемая когорта из академической статьи: там обычно тренировочный
сплит VoxCeleb с известными спикерами и гарантированным разнообразием.
Здесь — краудсорс-клипы без спикер-меток, разнообразие голосов не
гарантировано, только вероятно (разные люди начитывали разные команды).
Работать может хуже, чем в статьях с настоящей когортой — не декларируется
на веру, а проверяется тем же scripts/eval_der.py, что и остальное.

    python scripts/build_cohort.py                # 300 клипов по умолчанию
    python scripts/build_cohort.py --count 500
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diarize_npu import MODEL_FILENAME, WINDOW_FRAMES  # noqa: E402
from src.diarize_npu import _compile_model  # noqa: E402
from src.fbank import fbank_for_npu  # noqa: E402

GOLOS_PARQUET_URL = (
    "https://huggingface.co/datasets/bond005/sberdevices_golos_10h_crowd/"
    "resolve/main/data/test-00000-of-00003-cad0cfaddbc8fa71.parquet"
)
RATE = 16000


def _read_wav_bytes(raw: bytes) -> np.ndarray:
    import io
    with wave.open(io.BytesIO(raw)) as wf:
        assert wf.getframerate() == RATE
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--model-dir", default="./models/wespeaker")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", default=None, help="по умолчанию — <model-dir>/cohort.npy")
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
    print(f"Строк в сплите: {len(table)}; беру {args.count} с достаточной длительностью.")

    compiled = _compile_model(Path(args.model_dir) / MODEL_FILENAME, args.device)
    output = compiled.output(0)

    embeddings: list[np.ndarray] = []
    for row in table:
        if len(embeddings) >= args.count:
            break
        audio = _read_wav_bytes(row["audio"]["bytes"])
        duration = len(audio) / RATE
        if not (1.0 <= duration <= 10.0):
            continue
        features, valid = fbank_for_npu(audio, WINDOW_FRAMES)
        if valid < 40:
            continue
        vector = compiled([features])[output].reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-9:
            continue
        embeddings.append(vector / norm)

    if len(embeddings) < args.count:
        print(f"Предупреждение: набралось только {len(embeddings)} из {args.count} — "
              "в сплите не хватило подходящих по длительности клипов.", file=sys.stderr)

    cohort = np.asarray(embeddings, dtype=np.float32)
    out_path = Path(args.out) if args.out else Path(args.model_dir) / "cohort.npy"
    np.save(out_path, cohort)
    print(f"Готово: {out_path} ({cohort.shape[0]} векторов, {cohort.nbytes / 1024:.0f} КБ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

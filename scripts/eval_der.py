#!/usr/bin/env python3
"""
Считает DER (Diarization Error Rate) на записи с эталонной разметкой RTTM.

Отвечает на вопрос, который validate_diarization.py не может закрыть в
принципе: не «похоже ли разделение на голос» (независимая проверка по F0),
а насколько оно СОВПАДАЕТ с реальной ручной разметкой говорящих. Формула и
её обоснование — в src/der.py.

    python scripts/fetch_ami_sample.py                      # один раз
    python scripts/eval_der.py --audio output/_ami_eval/ES2004a.wav \\
        --rttm output/_ami_eval/ES2004a.rttm --diarize-backend neural

ASR (Whisper) в этом скрипте не запускается вовсе: diarize() — чистая
функция audio -> список говорящих, текст ей не нужен.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio_prep import prepare_audio  # noqa: E402
from src.der import compute_der, parse_rttm  # noqa: E402
from src.diarize_npu import DiarizationError  # noqa: E402
from src.diarize_npu import diarize as diarize_npu  # noqa: E402
from src.vad import VadConfig, detect_speech  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--rttm", required=True)
    parser.add_argument("--model-dir", default="./models/wespeaker")
    parser.add_argument("--device", default="CPU", help="устройство эмбеддингов (и сегментации, если не указано отдельно)")
    parser.add_argument("--diarize-backend", choices=["energy", "neural"], default="neural")
    parser.add_argument("--segmentation-model-dir", default="./models/pyannote-segmentation")
    parser.add_argument("--segmentation-device", default=None)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--cluster-method", choices=["agglomerative", "hdbscan"], default="agglomerative")
    parser.add_argument("--use-umap", action="store_true")
    parser.add_argument("--cohort", default=None, help="путь к когорте для AS-Norm")
    parser.add_argument("--as-norm-threshold", type=float, default=None)
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--skip-overlap", action="store_true")
    parser.add_argument("--min-turn-s", type=float, default=0.20)
    parser.add_argument("--embedding-model", choices=["ecapa", "community1"], default="ecapa")
    args = parser.parse_args()

    audio = prepare_audio(Path(args.audio), Path("./output/_ami_eval")).samples
    reference = parse_rttm(Path(args.rttm))
    if not reference:
        print(f"В RTTM не нашлось ни одной записи SPEAKER: {args.rttm}", file=sys.stderr)
        return 1

    speech = detect_speech(audio, VadConfig())
    print(f"Аудио: {len(audio) / 16000:.1f} с; речь по VAD: {speech.speech_seconds:.1f} с; "
          f"говорящих в эталоне: {len(set(r[2] for r in reference))}")

    try:
        result = diarize_npu(
            audio, speech, Path(args.model_dir), device=args.device,
            num_speakers=args.num_speakers, threshold=args.threshold,
            backend=args.diarize_backend,
            segmentation_model_dir=Path(args.segmentation_model_dir),
            segmentation_device=args.segmentation_device or args.device,
            cluster_method=args.cluster_method, use_umap=args.use_umap,
            cohort_path=Path(args.cohort) if args.cohort else None,
            as_norm_threshold=args.as_norm_threshold,
            min_turn_s=args.min_turn_s,
            embedding_model=args.embedding_model,
        )
    except DiarizationError as e:
        print(f"Ошибка диаризации: {e}", file=sys.stderr)
        return 1

    print(f"Гипотеза ({args.diarize_backend}, {result.device}, кластеризация "
          f"{args.cluster_method}{'+umap' if args.use_umap else ''}): говорящих найдено "
          f"{result.speaker_count}, уверенность {result.confidence:.2f}\n")

    der = compute_der(
        reference, result.segments,
        collar_s=args.collar, skip_overlap=args.skip_overlap,
    )

    print("=" * 60)
    print(f"DER: {der.der:.1%}  (collar={args.collar}с, skip_overlap={args.skip_overlap})")
    print("=" * 60)
    print(f"  пропущено (miss):        {der.miss_s:7.1f} с")
    print(f"  ложная тревога (fa):     {der.false_alarm_s:7.1f} с")
    print(f"  перепутан спикер (conf): {der.confusion_s:7.1f} с")
    print(f"  всего эталонной речи:    {der.total_ref_s:7.1f} с (с учётом наложений)")
    print(f"  сопоставление меток:     {der.mapping}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

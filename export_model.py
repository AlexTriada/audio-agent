#!/usr/bin/env python3
"""
Разовая подготовка моделей: скачивание и конвертация в формат для NPU.

  python export_model.py                       # Whisper по уровню из config.yaml
  python export_model.py --quality normal      # Whisper medium
  python export_model.py --speaker-model       # только модель голосов (WeSpeaker)
  python export_model.py --segmentation-model  # только модель сегментации (pyannote)
  python export_model.py --all                 # Whisper + обе модели диаризации

Интернет нужен только на этом шаге. Дальше агент работает офлайн.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

WESPEAKER_REPO = "Wespeaker/wespeaker-ecapa-tdnn512-LM"
WESPEAKER_FILE = "voxceleb_ECAPA512_LM.onnx"

# Сегментация речи по говорящим. Берётся именно ONNX-экспорт от onnx-community,
# а не оригинальный pyannote/segmentation-3.0: оригинал гейтован (нужен токен
# HuggingFace и принятие условий), а этот — MIT и открытый, что сохраняет
# офлайн-сценарий. Веса те же, экспорт fp32; квантованные варианты из того же
# репозитория заточены под onnxruntime на CPU и здесь не используются.
SEGMENTATION_REPO = "onnx-community/pyannote-segmentation-3.0"
SEGMENTATION_REMOTE = "onnx/model.onnx"
SEGMENTATION_FILE = "segmentation-3.0.onnx"


def export_whisper(source: str, out_dir: Path, weight_format: str) -> None:
    if (out_dir / "openvino_encoder_model.xml").is_file():
        print(f"Whisper уже сконвертирован: {out_dir}")
        return

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "optimum.commands.optimum_cli",
        "export", "openvino",
        "--model", source,
        "--task", "automatic-speech-recognition-with-past",
        "--weight-format", weight_format,
        str(out_dir),
    ]
    print("Конвертация Whisper в OpenVINO IR:\n  " + " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(
            "Конвертация не удалась. Частые причины: не установлен optimum-intel, "
            "нет доступа к сети, мало места на диске."
        )

    # WhisperPipeline из openvino-genai требует IR токенизатора рядом с моделью.
    missing = [n for n in ("openvino_tokenizer.xml", "openvino_detokenizer.xml")
               if not (out_dir / n).is_file()]
    if missing:
        print(f"Дособираю IR токенизатора: {', '.join(missing)}")
        _export_tokenizer(source, out_dir)
    print(f"Готово: {out_dir}")


def _export_tokenizer(source: str, out_dir: Path) -> None:
    try:
        import openvino as ov
        from openvino_tokenizers import convert_tokenizer
        from transformers import AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            f"Не удалось импортировать openvino-tokenizers/transformers: {e}. "
            "Установите зависимости: pip install -r requirements.txt"
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(source)
    converted, detokenizer = convert_tokenizer(tokenizer, with_detokenizer=True)
    ov.save_model(converted, out_dir / "openvino_tokenizer.xml")
    ov.save_model(detokenizer, out_dir / "openvino_detokenizer.xml")


def download_speaker_model(out_dir: Path) -> None:
    target = out_dir / WESPEAKER_FILE
    if target.is_file():
        print(f"Модель диаризации уже на месте: {target}")
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit(
            "huggingface_hub не установлен: pip install -r requirements.txt"
        ) from e

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {WESPEAKER_REPO}/{WESPEAKER_FILE} (~25 МБ)...")
    path = hf_hub_download(repo_id=WESPEAKER_REPO, filename=WESPEAKER_FILE)
    target.write_bytes(Path(path).read_bytes())
    print(f"Готово: {target}")


def download_segmentation_model(out_dir: Path) -> None:
    """
    Скачивает модель нейросетевой сегментации речи по говорящим.

    Каталог отдельный от WeSpeaker сознательно: рядом с моделью OpenVINO
    создаёт `.ov_cache` со скомпилированным блобом, а эти две модели могут
    исполняться на разных устройствах.
    """
    target = out_dir / SEGMENTATION_FILE
    if target.is_file():
        print(f"Модель сегментации уже на месте: {target}")
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit(
            "huggingface_hub не установлен: pip install -r requirements.txt"
        ) from e

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {SEGMENTATION_REPO}/{SEGMENTATION_REMOTE} (~6 МБ)...")
    path = hf_hub_download(repo_id=SEGMENTATION_REPO, filename=SEGMENTATION_REMOTE)
    target.write_bytes(Path(path).read_bytes())

    # Конфиг кладём рядом: по нему сверяется геометрия кадров (offset/step)
    # и порядок классов powerset — от них зависят все таймкоды реплик.
    for name in ("config.json", "preprocessor_config.json"):
        try:
            meta = hf_hub_download(repo_id=SEGMENTATION_REPO, filename=name)
            (out_dir / name).write_bytes(Path(meta).read_bytes())
        except Exception as e:  # noqa: BLE001 — без конфига модель всё равно работает
            print(f"  предупреждение: не удалось скачать {name}: {e}")
    print(f"Готово: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quality", choices=["fast", "normal"])
    parser.add_argument("--weight-format", default="int8", choices=["int8", "int4", "fp16"],
                        help="int8 — рекомендуется для NPU; int4 быстрее, но заметно теряет на русском")
    parser.add_argument("--speaker-model", action="store_true", help="только модель голосов (WeSpeaker)")
    parser.add_argument("--segmentation-model", action="store_true",
                        help="только модель сегментации речи (pyannote)")
    parser.add_argument("--all", action="store_true", help="Whisper + обе модели диаризации")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    segmentation_dir = Path(
        cfg["diarization"].get("segmentation", {}).get("model_dir", "./models/pyannote-segmentation")
    )

    if args.speaker_model or args.segmentation_model:
        if args.speaker_model:
            download_speaker_model(Path(cfg["diarization"]["model_dir"]))
        if args.segmentation_model:
            download_segmentation_model(segmentation_dir)
        return 0

    quality = args.quality or cfg["asr"]["quality"]
    entry = cfg["asr"]["models"][quality]
    export_whisper(entry["source"], Path(entry["dir"]), args.weight_format)

    if args.all:
        download_speaker_model(Path(cfg["diarization"]["model_dir"]))
        download_segmentation_model(segmentation_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

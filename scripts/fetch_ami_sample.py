#!/usr/bin/env python3
"""
Скачивает запись из AMI Meeting Corpus + эталонную разметку говорящих (RTTM)
для проверки диаризации метрикой DER (см. scripts/eval_der.py).

Оба источника свободные, без токена и без регистрации:
  - аудио: зеркало AMI Corpus (groups.inf.ed.ac.uk), Mix-Headset запись;
  - RTTM: BUTSpeechFIT/AMI-diarization-setup — производная разметка от
    официальной ручной аннотации AMI v1.6.2.

Запись на английском — для диаризации это не помеха (задача акустическая,
не языковая), но домен другой (студийная запись на 4 headset-микрофона,
а не одноканальная запись разговора) — числа DER стоит воспринимать как
направление (стало лучше/хуже), а не как абсолютную оценку для русских
записей пользователя.

    python scripts/fetch_ami_sample.py
    python scripts/fetch_ami_sample.py --meeting ES2004b
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

RTTM_URL = "https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/main/only_words/rttms/test/{meeting}.rttm"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/{meeting}.Mix-Headset.wav"


def download(url: str, target: Path) -> None:
    if target.is_file():
        print(f"Уже на месте: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {url} ...")
    urllib.request.urlretrieve(url, target)
    print(f"Готово: {target} ({target.stat().st_size / 1024 / 1024:.1f} МБ)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meeting", default="ES2004a", help="ID записи из test-сплита AMI")
    parser.add_argument("--out-dir", default="./output/_ami_eval")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    try:
        download(RTTM_URL.format(meeting=args.meeting), out_dir / f"{args.meeting}.rttm")
        download(AUDIO_URL.format(meeting=args.meeting), out_dir / f"{args.meeting}.wav")
    except Exception as e:  # noqa: BLE001
        print(f"Не удалось скачать: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

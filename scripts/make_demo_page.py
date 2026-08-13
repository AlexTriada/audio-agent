#!/usr/bin/env python3
"""
Конвертирует JSON-вывод main.py в markdown-транскрипт для публичной демо-
страницы (формат: `# Транскрипт: <файл>` / таблица «Сводка» / список
«Реплики» с `[HH:MM:SS.mmm — HH:MM:SS.mmm] Говорящий X:`).

Не часть основного пайплайна — разовый инструмент для витрины в README/
демо-папках, не входит в export_formats.py, т.к. это другой формат
представления тех же данных, не альтернатива основному .md экспорту.

    python scripts/make_demo_page.py --json output/_x/file.json --out output/_x/file_transcript.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _timestamp(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-name", help="имя файла в заголовке (по умолчанию — из meta.Файл)")
    args = parser.parse_args()

    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    meta, speakers, segments = data["meta"], data["speakers"], data["segments"]

    duration_s = float(meta["Длительность"].split()[0])
    total_words = sum(len(seg["text"].split()) for seg in segments)

    letters = {
        spk: chr(ord("A") + i)
        for i, spk in enumerate(sorted({seg["speaker"] for seg in segments}))
    }

    source_name = args.source_name or meta.get("Файл", "—")
    lines = [
        f"# Транскрипт: {source_name}",
        "",
        "## Сводка",
        "",
        "| Показатель | Значение |",
        "| --- | ---: |",
        f"| Длительность | {_timestamp(duration_s)} |",
        f"| Реплик | {len(segments)} |",
        f"| Говорящих | {len(speakers)} |",
        f"| Слов | {total_words} |",
        "",
        "## Реплики",
        "",
    ]
    for seg in segments:
        letter = letters[seg["speaker"]]
        lines.append(
            f"- **[{_timestamp(seg['start'])} — {_timestamp(seg['end'])}] "
            f"Говорящий {letter}:** {seg['text'].strip()}"
        )

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Готово: {args.out} ({len(segments)} реплик, {total_words} слов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

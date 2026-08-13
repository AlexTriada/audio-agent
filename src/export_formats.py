"""Экспорт транскрипта: JSON, TXT, SRT, VTT, Markdown."""

from __future__ import annotations

import json
from pathlib import Path

from .merge import SpeakerStats, TranscriptSegment


def _hms(seconds: float, sep: str = ",") -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:  # защита от округления 59.9996 -> 60.000
        ms, s = 0, s + 1
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _short(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def write_json(segments: list[TranscriptSegment], stats: list[SpeakerStats], meta: dict, path: Path) -> None:
    payload = {
        "meta": meta,
        "speakers": [
            {
                "speaker": s.speaker,
                "total_time_s": round(s.total_time_s, 2),
                "word_count": s.word_count,
                "segment_count": s.segment_count,
                "words_per_minute": round(s.words_per_minute, 1),
            }
            for s in stats
        ],
        "segments": [
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker": seg.speaker,
                "text": seg.text,
            }
            for seg in segments
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_txt(segments: list[TranscriptSegment], path: Path) -> None:
    lines = [f"[{_short(seg.start)}] {seg.speaker}: {seg.text}" for seg in segments]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(segments: list[TranscriptSegment], path: Path) -> None:
    blocks = []
    for index, seg in enumerate(segments, start=1):
        blocks.append(
            f"{index}\n{_hms(seg.start)} --> {_hms(seg.end)}\n{seg.speaker}: {seg.text}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


def write_vtt(segments: list[TranscriptSegment], path: Path) -> None:
    blocks = ["WEBVTT\n"]
    for seg in segments:
        blocks.append(
            f"{_hms(seg.start, '.')} --> {_hms(seg.end, '.')}\n{seg.speaker}: {seg.text}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


def write_markdown(segments: list[TranscriptSegment], stats: list[SpeakerStats], meta: dict, path: Path) -> None:
    # Ключи meta — те же, что показываются в HTML-отчёте, чтобы форматы
    # не расходились между собой.
    lines = [f"# Транскрипт: {meta.get('Файл', '—')}", ""]
    for key in ("Длительность", "Модель ASR", "Устройство ASR", "Устройство диаризации"):
        if key in meta:
            lines.append(f"{key}: {meta[key]}  ")
    lines.append(f"Говорящих: {len(stats)}")
    lines.append("")

    current: str | None = None
    for seg in segments:
        if seg.speaker != current:
            lines.append("")
            lines.append(f"**{seg.speaker}** _({_short(seg.start)})_")
            current = seg.speaker
        lines.append(seg.text)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


WRITERS = {
    "json": "write_json",
    "txt": "write_txt",
    "srt": "write_srt",
    "vtt": "write_vtt",
    "md": "write_markdown",
}


def write_all(
    formats: list[str],
    segments: list[TranscriptSegment],
    stats: list[SpeakerStats],
    meta: dict,
    out_dir: Path,
    base_name: str,
) -> list[Path]:
    written: list[Path] = []
    for fmt in formats:
        path = out_dir / f"{base_name}.{fmt}"
        if fmt == "json":
            write_json(segments, stats, meta, path)
        elif fmt == "txt":
            write_txt(segments, path)
        elif fmt == "srt":
            write_srt(segments, path)
        elif fmt == "vtt":
            write_vtt(segments, path)
        elif fmt == "md":
            write_markdown(segments, stats, meta, path)
        else:
            continue
        written.append(path)
    return written

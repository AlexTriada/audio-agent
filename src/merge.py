"""
Слияние транскрипта и диаризации.

Наивный подход — присвоить всему ASR-сегменту одного говорящего по
наибольшему перекрытию. Его слабое место видно на реальных записях: Whisper
режет аудио по своей логике и регулярно склеивает в один сегмент конец
реплики одного человека и начало реплики другого. Тогда целая фраза
уезжает не тому спикеру.

Здесь сегмент, пересекающий границу смены говорящего, разрезается, а текст
делится между частями пропорционально их длительности по границам слов.
Честное ограничение: деление пропорционально времени — приближение. Точное
решение требует выравнивания на уровне слов (forced alignment), то есть
ещё одной нейросети в графе; при коротком «хвосте» чужой речи разрез может
сместиться на слово-два. Чтобы не резать ради шума, разрез выполняется
только когда чужая часть длится дольше min_split_s.
"""

from __future__ import annotations

from dataclasses import dataclass

from .asr_npu import ASRSegment
from .diarize_npu import SpeakerSegment, majority_speaker, nearest_speaker

UNKNOWN = "SPEAKER_UNKNOWN"


@dataclass
class TranscriptSegment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class SpeakerStats:
    speaker: str
    total_time_s: float = 0.0
    word_count: int = 0
    segment_count: int = 0

    @property
    def words_per_minute(self) -> float:
        minutes = self.total_time_s / 60.0
        return self.word_count / minutes if minutes > 0 else 0.0


def _speaker_spans(start: float, end: float, speakers: list[SpeakerSegment]) -> list[tuple[float, float, str]]:
    """Разбивает [start, end] на непрерывные куски с одним говорящим."""
    points = {start, end}
    for seg in speakers:
        for value in (seg.start, seg.end):
            if start < value < end:
                points.add(value)

    ordered = sorted(points)
    spans: list[tuple[float, float, str]] = []
    for left, right in zip(ordered, ordered[1:]):
        if right - left <= 1e-6:
            continue
        who = majority_speaker(left, right, speakers) or nearest_speaker(left, right, speakers) or UNKNOWN
        if spans and spans[-1][2] == who:
            spans[-1] = (spans[-1][0], right, who)
        else:
            spans.append((left, right, who))
    return spans


def _split_text(text: str, spans: list[tuple[float, float, str]]) -> list[str]:
    """Делит текст между кусками пропорционально их длительности, по словам."""
    words = text.split()
    if not words:
        return ["" for _ in spans]

    total = sum(right - left for left, right, _ in spans)
    if total <= 0:
        return [text] + ["" for _ in spans[1:]]

    parts: list[str] = []
    taken = 0
    for index, (left, right, _) in enumerate(spans):
        if index == len(spans) - 1:
            count = len(words) - taken
        else:
            count = int(round(len(words) * (right - left) / total))
            count = max(0, min(count, len(words) - taken))
        parts.append(" ".join(words[taken: taken + count]))
        taken += count
    return parts


def assign_speakers(
    asr_segments: list[ASRSegment],
    speaker_segments: list[SpeakerSegment],
    min_split_s: float = 0.8,
) -> list[TranscriptSegment]:
    result: list[TranscriptSegment] = []

    for seg in asr_segments:
        spans = _speaker_spans(seg.start, seg.end, speaker_segments)
        significant = [s for s in spans if s[1] - s[0] >= min_split_s]

        if len(significant) <= 1:
            who = majority_speaker(seg.start, seg.end, speaker_segments) or nearest_speaker(seg.start, seg.end, speaker_segments) or UNKNOWN
            result.append(TranscriptSegment(seg.start, seg.end, who, seg.text))
            continue

        for (left, right, who), part in zip(significant, _split_text(seg.text, significant)):
            if part.strip():
                result.append(TranscriptSegment(left, right, who, part.strip()))

    result.sort(key=lambda s: s.start)
    return result


def compute_speaker_stats(segments: list[TranscriptSegment]) -> list[SpeakerStats]:
    stats: dict[str, SpeakerStats] = {}
    for seg in segments:
        entry = stats.setdefault(seg.speaker, SpeakerStats(speaker=seg.speaker))
        entry.total_time_s += max(0.0, seg.end - seg.start)
        entry.word_count += len(seg.text.split())
        entry.segment_count += 1
    return sorted(stats.values(), key=lambda s: s.total_time_s, reverse=True)

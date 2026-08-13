"""
DER (Diarization Error Rate) — стандартная метрика точности диаризации.

Алгоритм переиспользуется, не переизобретается: формула сверена с исходником
pyannote.metrics (pyannote/metrics/identification.py, diarization.py). Здесь
отличается только реализация двух мест, где у pyannote тяжёлые зависимости:

  * оптимальное сопоставление hyp-меток с ref-метками — у pyannote венгерский
    алгоритм (scipy.optimize.linear_sum_assignment) по суммарному перекрытию
    за весь файл. Здесь — полный перебор перестановок (говорящих обычно <=6,
    до 720 вариантов, тривиально быстро): тот же результат, без scipy как
    рантайм-зависимости (её нет в requirements.txt — см. src/cluster.py про
    scikit-learn, тот же принцип: чисел говорящих всегда мало, полный
    перебор дешевле пакета).
  * временная ось — у pyannote точная интервальная арифметика, здесь —
    дискретизация по кадрам (10 мс по умолчанию), как и весь остальной
    проект (src/segment_npu.py: frames_to_turns, smooth_activity).
    Расхождение с точным расчётом на этом масштабе пренебрежимо, а стиль
    совпадает с кодовой базой.

Обработка наложения голосов (когда одновременно говорят двое) — та часть,
которую легко сделать неверно, и здесь уже было две редакции. На каждом
кадре N_ref — число одновременно активных ref-говорящих (может быть >1).
N_hyp — тоже может быть >1: гипотеза диаризации архитектурно способна на
это (см. `_segments_from_turns` в `src/diarize_npu.py` — на наложении
голосов `frames_to_turns` создаёт отдельный `SpeechTurn` на каждого
локального говорящего, и оба доходят до финального списка сегментов).
Первая редакция этого модуля ошибочно считала N_hyp всегда <=1 и брала
только одну метку на кадр (`sorted(labels)[0]`) — из-за этого DER занижал
точность на каждом наложении, даже если гипотеза называла обоих говорящих
верно. Проверено на реальном выводе: 37 пар перекрывающихся сегментов
разных спикеров на одной записи, все выбрасывались при счёте.

Текущая формула, обобщённая на произвольные N_ref и N_hyp: `matched =
min(N_ref, N_hyp)`; из переназначенных по глобальному сопоставлению
hyp-меток берётся пересечение с множеством активных ref-меток —
`correct = |mapped(hyp_set) ∩ ref_set|`, но не больше `matched` (защита от
вырожденного случая, когда две hyp-метки после сопоставления совпадают).
`confusion = matched - correct`. `miss = N_ref - matched` — недостающие
голоса при наложении считаются пропущенными, а не игнорируются целиком.
`false_alarm = N_hyp - matched`. При N_hyp<=1 формула даёт ровно то же,
что была раньше — это не смена конвенции, а её обобщение. `total` — сумма
N_ref по кадрам: кадр с двумя одновременными говорящими считается дважды
в знаменателе — это NIST-конвенция, не «один кадр = одна единица».
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path


@dataclass
class DerResult:
    der: float
    miss_s: float
    false_alarm_s: float
    confusion_s: float
    total_ref_s: float
    scored_s: float
    mapping: dict[str, str]


def parse_rttm(path: Path) -> list[tuple[float, float, str]]:
    """(start, end, speaker_id) по каждой строке SPEAKER стандартного RTTM."""
    segments: list[tuple[float, float, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0] != "SPEAKER":
            continue
        start, duration, speaker = float(parts[3]), float(parts[4]), parts[7]
        if duration > 0:
            segments.append((start, start + duration, speaker))
    return segments


def _label_frames(
    intervals: list[tuple[float, float, str]],
    frame_s: float,
    frame_count: int,
) -> list[frozenset[str]]:
    """Множество активных меток на каждом кадре (может быть >1 — наложение)."""
    frames: list[set[str]] = [set() for _ in range(frame_count)]
    for start, end, label in intervals:
        first = max(0, int(start / frame_s))
        last = min(frame_count, int(round(end / frame_s)))
        for i in range(first, last):
            frames[i].add(label)
    return [frozenset(f) for f in frames]


def _boundary_mask(
    intervals: list[tuple[float, float, str]],
    frame_s: float,
    frame_count: int,
    collar_s: float,
) -> list[bool]:
    """True — кадр попадает в collar_s от границы хотя бы одного интервала."""
    if collar_s <= 0:
        return [False] * frame_count
    mask = [False] * frame_count
    collar_frames = int(round(collar_s / frame_s))
    for start, end, _ in intervals:
        for boundary in (start, end):
            center = int(round(boundary / frame_s))
            for i in range(max(0, center - collar_frames), min(frame_count, center + collar_frames + 1)):
                mask[i] = True
    return mask


def _best_mapping(
    ref_frames: list[frozenset[str]],
    hyp_frames: list[frozenset[str]],
    scored: list[bool],
) -> dict[str, str]:
    """
    Перестановка hyp-меток -> ref-меток, максимизирующая суммарное
    перекрытие. Полный перебор: говорящих мало (см. докстринг модуля).
    """
    overlap: dict[tuple[str, str], int] = {}
    hyp_labels: set[str] = set()
    ref_labels: set[str] = set()
    for ref_set, hyp_set, keep in zip(ref_frames, hyp_frames, scored):
        if not keep or not hyp_set:
            continue
        for hyp in hyp_set:
            hyp_labels.add(hyp)
            for ref in ref_set:
                ref_labels.add(ref)
                overlap[(hyp, ref)] = overlap.get((hyp, ref), 0) + 1

    if not hyp_labels or not ref_labels:
        return {}

    hyp_list = sorted(hyp_labels)
    ref_list = sorted(ref_labels)
    best_score, best_mapping = -1, {}
    # Перебираем размещения меньшего множества в большее — так перестановок
    # заведомо не больше, чем max(|hyp|, |ref|)!.
    if len(hyp_list) <= len(ref_list):
        for combo in permutations(ref_list, len(hyp_list)):
            score = sum(overlap.get((h, r), 0) for h, r in zip(hyp_list, combo))
            if score > best_score:
                best_score, best_mapping = score, dict(zip(hyp_list, combo))
    else:
        for combo in permutations(hyp_list, len(ref_list)):
            score = sum(overlap.get((h, r), 0) for h, r in zip(combo, ref_list))
            if score > best_score:
                best_score, best_mapping = score, dict(zip(combo, ref_list))
    return best_mapping


def compute_der(
    reference: list[tuple[float, float, str]],
    hypothesis,
    frame_s: float = 0.01,
    collar_s: float = 0.25,
    skip_overlap: bool = False,
) -> DerResult:
    """
    hypothesis — список объектов с полями start/end/speaker (SpeakerSegment
    или совместимый по атрибутам), либо кортежей (start, end, speaker).
    """
    hyp_intervals = [
        (h.start, h.end, h.speaker) if hasattr(h, "speaker") else tuple(h)
        for h in hypothesis
    ]
    if not reference:
        return DerResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    end_time = max(
        [e for _, e, _ in reference] + [e for _, e, _ in hyp_intervals] + [0.0]
    )
    frame_count = max(1, int(end_time / frame_s) + 1)

    ref_frames = _label_frames(reference, frame_s, frame_count)
    hyp_frames = _label_frames(hyp_intervals, frame_s, frame_count)

    boundary = _boundary_mask(reference, frame_s, frame_count, collar_s)
    scored = [
        (not boundary[i]) and not (skip_overlap and len(ref_frames[i]) > 1)
        for i in range(frame_count)
    ]

    mapping = _best_mapping(ref_frames, hyp_frames, scored)

    total = miss = false_alarm = confusion = 0
    for ref_set, hyp_set, keep in zip(ref_frames, hyp_frames, scored):
        if not keep:
            continue
        n_ref = len(ref_set)
        n_hyp = len(hyp_set)
        matched = min(n_ref, n_hyp)
        total += n_ref

        mapped_hyp = {mapping.get(h, h) for h in hyp_set}
        correct = min(len(mapped_hyp & ref_set), matched)
        confusion += matched - correct
        miss += n_ref - matched
        false_alarm += n_hyp - matched

    scored_frames = sum(1 for k in scored if k)
    total_s = total * frame_s
    der = (miss + false_alarm + confusion) / total if total > 0 else 0.0

    return DerResult(
        der=der,
        miss_s=miss * frame_s,
        false_alarm_s=false_alarm * frame_s,
        confusion_s=confusion * frame_s,
        total_ref_s=total_s,
        scored_s=scored_frames * frame_s,
        mapping=mapping,
    )

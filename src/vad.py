"""
Энергетический детектор речи (VAD) с адаптивной калибровкой шума.

Назначение — не «улучшить распознавание», а решить конкретную наблюдаемую
проблему Whisper: на тишине и фоновом шуме декодер уверенно выдаёт связный
текст, которого в аудио нет («спасибо за просмотр», повторяющиеся короткие
реплики, сегмент на 20+ секунд с одним словом). Бороться с этим списком
запрещённых фраз — плохая идея: список зависит от языка, домена и версии
модели, и он выкидывает реальную речь, если человек действительно сказал
эту фразу. Здесь используется независимый от текста критерий: сегмент
принимается, только если он опирается на измеренную энергию речи.

VAD намеренно не нейросетевой. Silero VAD и подобные дали бы более точные
границы, но это ещё одна модель в графе исполнения и ещё одна зависимость,
а для задачи «отсечь тишину и подрезать раздутые сегменты» достаточно
энергетического критерия с калибровкой под конкретную запись.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class VadConfig:
    frame_ms: float = 30.0
    # Абсолютный пол: кадры тише этого уровня не считаются речью никогда.
    floor_dbfs: float = -62.0
    # Насколько кадр должен превышать калиброванный уровень шума записи.
    min_snr_db: float = 12.0
    # Насколько ниже пикового уровня речи порог обязан остаться. Страховка
    # для записей, где пауз почти нет и оценка фона завышена.
    peak_margin_db: float = 10.0
    # Речевые участки короче этого отбрасываются как щелчки/призвуки.
    min_speech_s: float = 0.35
    # Паузы короче этого не разрывают речевой участок.
    max_gap_s: float = 0.30


@dataclass
class VadResult:
    runs: list[tuple[float, float]]
    noise_dbfs: float
    speech_seconds: float
    total_seconds: float
    frame_dbfs: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def speech_ratio(self) -> float:
        return self.speech_seconds / self.total_seconds if self.total_seconds > 0 else 0.0


def _frame_dbfs(audio: np.ndarray, frame_len: int) -> np.ndarray:
    if len(audio) < frame_len:
        return np.zeros(0, dtype=np.float64)
    count = len(audio) // frame_len
    frames = audio[: count * frame_len].reshape(count, frame_len).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return 20.0 * np.log10(np.maximum(rms, 1e-12))


def _merge_runs(flags: np.ndarray, frame_s: float, cfg: VadConfig) -> list[tuple[float, float]]:
    runs: list[tuple[float, float]] = []
    start: int | None = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start * frame_s, i * frame_s))
            start = None
    if start is not None:
        runs.append((start * frame_s, len(flags) * frame_s))

    # Склейка близких участков: дыхание и короткие паузы внутри фразы
    merged: list[tuple[float, float]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= cfg.max_gap_s:
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)

    return [(a, b) for a, b in merged if b - a >= cfg.min_speech_s]


def detect_speech(audio: np.ndarray, cfg: VadConfig | None = None, sample_rate: int = SAMPLE_RATE) -> VadResult:
    """Возвращает речевые интервалы (в секундах от начала переданного массива)."""
    cfg = cfg or VadConfig()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    total_seconds = len(audio) / sample_rate

    frame_len = int(sample_rate * cfg.frame_ms / 1000.0)
    dbfs = _frame_dbfs(audio, frame_len)
    if len(dbfs) == 0:
        return VadResult([], -120.0, 0.0, total_seconds)

    # Калибровка по записи. Нижний перцентиль — оценка фона, верхний — оценка
    # уровня речи. Оба нужны: если пауз почти нет (плотный диалог, диктофонная
    # запись без тишины), нижний перцентиль попадает уже в речь, оценка фона
    # завышается, и порог уезжает выше самой речи — тогда VAD не находит
    # ничего. Ограничение сверху относительно пикового уровня не даёт порогу
    # подняться в рабочий диапазон речи.
    noise = float(np.percentile(dbfs, 10))
    peak = float(np.percentile(dbfs, 95))
    threshold = max(cfg.floor_dbfs, min(noise + cfg.min_snr_db, peak - cfg.peak_margin_db))

    frame_s = frame_len / sample_rate
    runs = _merge_runs(dbfs >= threshold, frame_s, cfg)
    speech_seconds = sum(b - a for a, b in runs)
    return VadResult(runs, noise, speech_seconds, total_seconds, dbfs)


def overlap_seconds(start: float, end: float, runs: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, r_end) - max(start, r_start)) for r_start, r_end in runs)


def clamp_to_speech(
    start: float,
    end: float,
    runs: list[tuple[float, float]],
    min_coverage_s: float = 0.35,
    min_coverage_ratio: float = 0.45,
) -> tuple[float, float] | None:
    """
    Проверяет сегмент по речевой энергии и при необходимости сужает его.

    Возвращает None, если сегмент опирается на слишком малую долю речи
    (почти наверняка галлюцинация на тишине), иначе — границы, обрезанные
    по самому длинному перекрывающемуся речевому участку. Обрезка лечит
    типичный артефакт Whisper, когда одно короткое слово получает таймкод
    на десятки секунд из-за паддинга окна.
    """
    duration = max(1e-6, end - start)
    hits = [
        (max(start, r_start), min(end, r_end), r_start, r_end)
        for r_start, r_end in runs
        if min(end, r_end) > max(start, r_start)
    ]
    if not hits:
        return None

    coverage = sum(b - a for a, b, _, _ in hits)
    if coverage < min_coverage_s or (duration >= 0.75 and coverage / duration < min_coverage_ratio):
        return None

    _, _, run_start, run_end = max(hits, key=lambda item: item[1] - item[0])
    return max(start, run_start), min(end, run_end)

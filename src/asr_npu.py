"""
Распознавание речи через OpenVINO GenAI WhisperPipeline на Intel NPU.

Помимо самого вызова модели здесь решается практическая проблема, которая
портит транскрипты сильнее, чем ошибки в словах: Whisper галлюцинирует на
тишине. На паузах декодер выдаёт связный, но не звучавший текст, а из-за
паддинга окна одно слово получает таймкод длиной в десятки секунд.

Применяются три независимых от текста фильтра:
  1. Сегмент должен опираться на измеренную энергию речи (VAD), иначе он
     отбрасывается; слишком широкий сегмент подрезается по речевому участку.
  2. Отбрасывается структурно пустой вывод декодера (без букв).
  3. Схлопываются вырожденные повторы: одна и та же короткая реплика,
     повторённая подряд на соседних интервалах — типичный признак зацикливания
     декодера, а не речи.

Списков запрещённых фраз здесь нет сознательно: они зависят от языка и
версии модели и удаляют настоящую речь, если человек действительно произнёс
такую фразу.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vad import VadResult, clamp_to_speech


class ASRError(RuntimeError):
    pass


@dataclass
class ASRSegment:
    start: float
    end: float
    text: str


@dataclass
class ASRResult:
    segments: list[ASRSegment]
    device: str
    elapsed_s: float
    audio_seconds: float
    dropped: list[dict] = field(default_factory=list)

    @property
    def real_time_factor(self) -> float:
        return self.elapsed_s / self.audio_seconds if self.audio_seconds > 0 else float("nan")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip(" .,!?—-")


def is_usable_text(text: str) -> bool:
    """Только структурная проверка: непустой вывод, содержащий буквы."""
    normalized = _normalize(text)
    return len(normalized) >= 2 and any(ch.isalpha() for ch in normalized)


def drop_degenerate_repeats(segments: list[ASRSegment], max_repeats: int = 2) -> tuple[list[ASRSegment], list[dict]]:
    """
    Схлопывает подряд идущие одинаковые короткие реплики.

    Порог max_repeats=2 оставляет естественные повторы («да, да»), но режет
    зацикливание декодера, где одно слово повторяется 5-10 раз подряд.
    Длинные фразы не трогаются: дословный повтор длинного предложения
    статистически почти наверняка настоящий.
    """
    kept: list[ASRSegment] = []
    dropped: list[dict] = []
    run_text: str | None = None
    run_len = 0

    for seg in segments:
        normalized = _normalize(seg.text)
        is_short = len(normalized.split()) <= 3
        if is_short and normalized == run_text:
            run_len += 1
            if run_len > max_repeats:
                dropped.append({
                    "reason": "degenerate_repeat",
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": seg.text,
                })
                continue
        else:
            run_text, run_len = (normalized if is_short else None), 1
        kept.append(seg)

    return kept, dropped


def _load_pipeline(model_dir: str, device: str):
    try:
        import openvino_genai
    except ImportError as e:
        raise ASRError(
            "openvino-genai не установлен. Выполните: pip install -r requirements.txt"
        ) from e

    if not Path(model_dir).is_dir():
        raise ASRError(
            f"Каталог модели не найден: {model_dir}\n"
            "Сконвертируйте модель один раз: python export_model.py"
        )
    # Без CACHE_DIR NPU перекомпилирует граф модели с нуля при каждом
    # запуске (десятки секунд-минуты); со второго запуска компиляция
    # заменяется загрузкой готового блоба с диска.
    cache_dir = Path(model_dir) / ".ov_cache"
    try:
        return openvino_genai.WhisperPipeline(model_dir, device, CACHE_DIR=str(cache_dir))
    except Exception as e:
        raise ASRError(
            f"Не удалось запустить WhisperPipeline на {device}: {e}\n"
            "Если устройство NPU: проверьте версию Intel NPU Driver и что модель "
            "экспортирована со статическими формами (python export_model.py)."
        ) from e


def _decode_chunk(
    pipe,
    chunk_audio: np.ndarray,
    offset: float,
    language: str,
    max_new_tokens: int,
    speech: VadResult,
    device: str,
    hotwords: str | None = None,
) -> tuple[list[ASRSegment], list[dict]]:
    """Один вызов Whisper на произвольный кусок аудио, с очисткой по VAD.

    offset — начало chunk_audio в системе координат исходного файла;
    таймкоды из ответа модели относительны началу chunk_audio.

    hotwords — список слов/имён через запятую, который GenAI подмешивает
    перед КАЖДЫМ окном декодирования (в отличие от initial_prompt, который
    действует только на первое окно, а у нас таких окон несколько — сначала
    весь файл, потом отдельные довызовы на непокрытых участках). Не меняет
    словарь модели и не гарантирует правильное написание, но заметно
    повышает шанс на редких именах и терминах, которые Whisper иначе
    подменяет похоже звучащими обычными словами.
    """
    try:
        raw = pipe.generate(
            chunk_audio.astype(np.float32).tolist(),
            max_new_tokens=max_new_tokens,
            language=f"<|{language}|>",
            task="transcribe",
            return_timestamps=True,
            **({"hotwords": hotwords} if hotwords else {}),
        )
    except Exception as e:
        raise ASRError(f"Ошибка распознавания на {device}: {e}") from e

    segments: list[ASRSegment] = []
    dropped: list[dict] = []
    for chunk in getattr(raw, "chunks", None) or []:
        text = (chunk.text or "").strip()
        rel_start, rel_end = float(chunk.start_ts), float(chunk.end_ts)
        # GenAI отдаёт -1.0, если таймкод для сегмента не определён.
        if rel_end <= rel_start or rel_start < 0:
            dropped.append({"reason": "invalid_timestamps",
                             "start": offset + max(rel_start, 0), "end": offset + rel_end, "text": text})
            continue
        if not is_usable_text(text):
            dropped.append({"reason": "empty_decode",
                             "start": offset + rel_start, "end": offset + rel_end, "text": text})
            continue
        start, end = offset + rel_start, offset + rel_end
        bounds = clamp_to_speech(start, end, speech.runs)
        if bounds is None:
            dropped.append({"reason": "no_speech_support", "start": start, "end": end, "text": text})
            continue
        segments.append(ASRSegment(start=bounds[0], end=bounds[1], text=text))
    return segments, dropped


def _uncovered_spans(
    runs: list[tuple[float, float]],
    segments: list[ASRSegment],
    min_coverage_ratio: float = 0.5,
) -> list[tuple[float, float]]:
    """
    VAD-участки, которые основной проход почти не задел текстом.

    Раньше здесь соседние непокрытые участки объединялись в один общий
    кусок ради лучшего контекста для Whisper. На практике это оказалось
    хуже: Whisper внутри объединённого куска снова сам выбирал, где резать
    на сегменты — и снова проглатывал короткие вставки второго говорящего,
    то есть частично возвращал ту самую проблему, ради которой затевался
    весь второй проход. Декодирование строго по одному VAD-участку за раз
    гарантирует, что у каждой границы диаризации будет свой ASR-сегмент;
    в обмен на это качество текста на самих непокрытых кусках ниже (нет
    контекста), а на стыках возможны лёгкие повторы — это осознанный
    компромисс в пользу отсутствия пропавших реплик.
    """
    uncovered: list[tuple[float, float]] = []
    for run_start, run_end in runs:
        duration = run_end - run_start
        covered = sum(
            max(0.0, min(run_end, s.end) - max(run_start, s.start)) for s in segments
        )
        if covered / duration < min_coverage_ratio:
            uncovered.append((run_start, run_end))
    return uncovered


def transcribe(
    audio: np.ndarray,
    speech: VadResult,
    model_dir: str | Path,
    device: str,
    language: str = "ru",
    max_new_tokens: int = 200,
    sample_rate: int = 16000,
    hotwords: str | None = None,
) -> ASRResult:
    """
    Распознаёт весь файл и очищает результат по речевой энергии.

    audio  — моно float32 16 кГц;
    speech — результат VAD по этому же массиву.

    Двухпроходная схема. Первый проход — весь файл одним вызовом Whisper:
    так декодер видит соседние фразы целиком и меньше ошибается на стыках
    слов, чем при нарезке на короткие независимые куски. Проблема в том,
    что внутренняя сегментация Whisper устроена независимо от VAD и от
    диаризации: если короткая чужая вставка (0.5-1.5 с) попадает в
    промежуток между сегментами, которые Whisper сам выбрал внутри своего
    30-секундного окна, для неё не находится текста вообще — реплика
    пропадает из транскрипта, хотя диаризация голос находит правильно.
    Второй проход точечно чинит именно это: для речевых участков VAD, почти
    не покрытых текстом после первого прохода, аудио декодируется заново,
    только по границам этого участка — теперь короткой вставке некуда
    потеряться. Дороже это ровно на число таких проблемных участков
    (обычно немного), а не на весь файл.
    """
    if hotwords and device.upper().startswith("NPU"):
        # Замер: hotwords на NPU падает с криптичной ошибкой OpenVINO
        # (Check '*roi_end <= *max_dim' failed) — похоже, добавленные токены
        # не влезают в скомпилированную статическую длину последовательности
        # декодера. На CPU и GPU работает и подтверждённо снижает ошибки на
        # редких словах. Останавливаемся заранее с понятным сообщением вместо
        # того, чтобы дать упасть в insider-исключение OpenVINO — тот же
        # принцип, что и для остальных отказов устройств в этом проекте:
        # никаких тихих обвалов и никаких непонятных трасс.
        raise ASRError(
            "asr.hotwords не работает на NPU (статические формы декодера не "
            "вмещают добавленные токены). Уберите hotwords из config.yaml, "
            "либо запустите с --allow-fallback (перейдёт на GPU/CPU), либо "
            "явно укажите asr.models.<уровень>.device: GPU или CPU."
        )

    pipe = _load_pipeline(str(model_dir), device)
    audio_seconds = len(audio) / sample_rate

    started = time.perf_counter()
    segments, dropped = _decode_chunk(
        pipe, audio, 0.0, language, max_new_tokens, speech, device, hotwords,
    )

    for run_start, run_end in _uncovered_spans(speech.runs, segments):
        start_sample, end_sample = int(run_start * sample_rate), int(run_end * sample_rate)
        run_audio = audio[start_sample:end_sample]
        if len(run_audio) == 0:
            continue
        extra_segments, extra_dropped = _decode_chunk(
            pipe, run_audio, run_start, language, max_new_tokens, speech, device, hotwords,
        )
        segments.extend(extra_segments)
        dropped.extend(extra_dropped)
    elapsed = time.perf_counter() - started

    segments, repeat_drops = drop_degenerate_repeats(sorted(segments, key=lambda s: s.start))
    dropped.extend(repeat_drops)
    segments.sort(key=lambda s: s.start)

    return ASRResult(
        segments=segments,
        device=device,
        elapsed_s=elapsed,
        audio_seconds=audio_seconds,
        dropped=dropped,
    )

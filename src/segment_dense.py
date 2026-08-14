"""
Плотная скользящая сегментация — точный порт схемы pyannote.audio
(`Inference` + `SpeakerDiarization`, Apache-2.0), на numpy/OpenVINO.

Зачем отдельный модуль рядом с `segment_npu.py`. Оба гоняют одну и ту же
модель (`pyannote/segmentation-3.0`, тот же ONNX, тот же вход), но по
принципиально разным схемам:

* `segment_npu.py` — редкий шаг (8 с), от каждого окна берётся только
  доверенная середина, argmax powerset на каждом окне отдельно. Дёшево
  (по одному инференсу на ~8 с записи), решения принимаются локально.
  Это наш дефолтный путь, замерен на AMI: DER 12.6%.

* здесь — шаг 10% длины окна (1 с при окне 10 с, перекрытие 90%), окно
  берётся ЦЕЛИКОМ, и наружу отдаётся argmax powerset-классов на плотной
  сетке (`active`). Дороже примерно в 8 раз по числу инференсов, но
  именно эта сетка окон нужна их же коду (`SpeakerDiarizationMixin.
  speaker_count`/`reconstruct`, вызывается напрямую из
  `src/diarize_npu.py`, ветка embedding_model="community1") — подсчёт
  числа говорящих и финальная сборка границ не наш перенос, а прямой
  вызов pyannote.audio.

Ключевое отличие от прошлой (неудачной) попытки интеграции: там окна
community-1-эмбеддинга нарезались по РЕДКОЙ сетке `segment_npu.py`, и
результат был заметно хуже нашего дефолта. Сетка окон — не деталь
реализации, а часть алгоритма.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .segment_npu import (
    FRAME_S,
    POWERSET,
    SAMPLE_RATE,
    WINDOW_S,
    WINDOW_SAMPLES,
    MODEL_FILENAME,
    SegmentationError,
    _compile_model,
    infer_batch,
)

# Шаг между окнами — 10% длительности окна, как в pyannote.audio
# (`Inference.step` по умолчанию: 0.1 * duration при warm_up == 0).
DEFAULT_STEP_S = 0.1 * WINDOW_S


@dataclass
class DenseSegmentation:
    """
    `probs` — (окна, кадры, 7) вероятности powerset-классов (softmax).
    `starts` — начало каждого окна в секундах от начала записи.
    `active` — (окна, кадры, 3) бинарная активность локальных говорящих
    (argmax powerset -> раскодировка), нужна и для масок эмбеддинга, и
    для подсчёта числа говорящих.
    """

    probs: np.ndarray
    active: np.ndarray
    starts: np.ndarray
    device: str
    step_s: float
    window_s: float = WINDOW_S
    frame_s: float = FRAME_S

    @property
    def window_count(self) -> int:
        return len(self.starts)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def dense_segment(
    audio: np.ndarray,
    model_dir: Path,
    device: str = "CPU",
    sample_rate: int = SAMPLE_RATE,
    step_s: float = DEFAULT_STEP_S,
) -> DenseSegmentation:
    """
    Прогоняет модель сегментации скользящим окном с перекрытием 90%.

    Сетка стартов — их `Inference.slide()`: полные окна с шагом `step_s`,
    последнее (если запись не делится на шаг без остатка) продолжает ту
    же сетку (старт = num_complete * step), а не выравнивается по концу
    записи, и дополняется нулями справа. Раньше здесь стояло END-выравнивание
    последнего окна — казалось разумнее (не тянуть вероятности вниз нулевым
    хвостом), но это была отсебятина: их код просто продолжает сетку и
    паддит нулями, без исключений под последнее окно. Записи короче одного
    окна дополняются нулями от начала — модель требует статического входа.
    """
    compiled = _compile_model(Path(model_dir) / MODEL_FILENAME, device)

    step_samples = max(1, int(round(step_s * sample_rate)))
    total = len(audio)

    num_complete = 1 + (total - WINDOW_SAMPLES) // step_samples if total >= WINDOW_SAMPLES else 0
    starts_samples = [i * step_samples for i in range(num_complete)]
    has_last_chunk = total < WINDOW_SAMPLES or (total - WINDOW_SAMPLES) % step_samples > 0
    if has_last_chunk:
        starts_samples.append(num_complete * step_samples)

    chunk_inputs = []
    for start_sample in starts_samples:
        chunk = audio[start_sample: start_sample + WINDOW_SAMPLES]
        if len(chunk) < WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, WINDOW_SAMPLES - len(chunk)))
        chunk_inputs.append([chunk.reshape(1, 1, -1).astype(np.float32)])

    # Асинхронная очередь вместо синхронного вызова по одному окну: при шаге
    # 1с (перекрытие 90%) окон легко тысячи на длинную запись, и между
    # синхронными вызовами NPU простаивал, пока CPU готовил следующий чанк.
    try:
        logits_list = infer_batch(compiled, chunk_inputs)
    except Exception as e:
        raise SegmentationError(f"Ошибка инференса сегментации на {device}: {e}") from e

    probs_arr = np.stack([_softmax(logits[0].astype(np.float64)) for logits in logits_list])
    active = POWERSET[np.argmax(probs_arr, axis=-1)]
    starts = np.asarray(starts_samples, dtype=np.float64) / sample_rate

    return DenseSegmentation(
        probs=probs_arr, active=active, starts=starts, device=device, step_s=step_s,
    )



"""
Нейросетевая сегментация речи по говорящим (pyannote segmentation-3.0).

Зачем это нужно поверх энергетического VAD. VAD отвечает на вопрос «здесь
есть речь?», а сегментация — на вопрос «здесь сменился говорящий?». Разница
видна на замере: нарезка речи на окна фиксированной длины не выровнена по
сменам говорящего, поэтому окно регулярно захватывает конец реплики одного
человека и начало реплики другого. Эмбеддинг такого окна — смесь двух
голосов, и смена говорящего просто не обнаруживается. На проверенной записи
двое подряд произносили почти одинаковые фразы, и обе уходили одному
человеку. Здесь границы реплик даёт обученная сеть, а окна для эмбеддинга
нарезаются уже внутри реплики, то есть по аудио одного голоса.

Что модель делает и чего не делает. На каждое окно в 10 с она выдаёт
покадровую разметку до трёх ОДНОВРЕМЕННЫХ говорящих плюс их наложения.
Номера говорящих локальны для окна: «спикер 1» в одном окне и «спикер 1» в
следующем — вообще не обязательно один человек. Поэтому сеть отвечает только
за границы, а кто есть кто — по-прежнему решают эмбеддинги WeSpeaker и
кластеризация в `cluster.py`. Это ровно та же схема, что у полного пайплайна
pyannote, просто исполняемая через OpenVINO.

Модель берётся из ONNX-экспорта `onnx-community/pyannote-segmentation-3.0`:
он под лицензией MIT и не гейтован, в отличие от оригинального
`pyannote/segmentation-3.0`, который требует токен HuggingFace. Torch в
рантайме не нужен — исполняется OpenVINO, как и остальные модели проекта.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

# Модель обучена на окнах ровно 10 с; вход статический — этого требует NPU.
WINDOW_S = 10.0
WINDOW_SAMPLES = int(WINDOW_S * SAMPLE_RATE)

# У двунаправленного LSTM на краях окна нет контекста с одной стороны, и
# разметка там заметно грубее. Поэтому от каждого окна берётся только
# середина, а окна идут с перекрытием: доверенные зоны стыкуются встык и
# покрывают запись ровно один раз, без дыр и без двойного учёта.
TRIM_S = 1.0
STEP_S = WINDOW_S - 2 * TRIM_S
STEP_SAMPLES = int(STEP_S * SAMPLE_RATE)

# Геометрия выхода: сколько сэмплов «съедает» рецептивное поле и с каким
# шагом идут кадры. Значения из preprocessor_config.json модели; проверяются
# в рантайме при компиляции, потому что от них зависят все таймкоды.
FRAME_OFFSET = 990
FRAME_STEP = 270
FRAME_S = FRAME_STEP / SAMPLE_RATE

MODEL_FILENAME = "segmentation-3.0.onnx"

# Порядок классов из config.json модели: 0 — тишина, 1-3 — по одному
# говорящему, 4-6 — пары одновременно говорящих.
POWERSET = np.array(
    [
        [False, False, False],  # NO_SPEAKER
        [True, False, False],   # SPEAKER_1
        [False, True, False],   # SPEAKER_2
        [False, False, True],   # SPEAKER_3
        [True, True, False],    # SPEAKERS_1_AND_2
        [True, False, True],    # SPEAKERS_1_AND_3
        [False, True, True],    # SPEAKERS_2_AND_3
    ],
    dtype=bool,
)
MAX_LOCAL_SPEAKERS = POWERSET.shape[1]


class SegmentationError(RuntimeError):
    pass


@dataclass
class SpeechTurn:
    """
    Непрерывная реплика одного говорящего.

    `local_id` осмыслен только внутри одного 10-секундного окна сегментации
    и не годится для сравнения говорящих между окнами — для этого считаются
    эмбеддинги. `exclusive` — части реплики, где этот голос звучит один;
    именно из них берутся окна для эмбеддинга, чтобы наложение чужой речи
    не портило вектор.
    """

    start: float
    end: float
    local_id: int
    exclusive: list[tuple[float, float]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def exclusive_seconds(self) -> float:
        return sum(end - start for start, end in self.exclusive)


@dataclass
class SegmentationResult:
    turns: list[SpeechTurn]
    device: str
    window_count: int
    speech_seconds: float
    overlap_seconds: float = 0.0
    frame_s: float = FRAME_S


def num_frames(num_samples: int) -> int:
    """Сколько кадров выдаст модель на вход длиной `num_samples`."""
    if num_samples < FRAME_OFFSET:
        return 0
    return (num_samples - FRAME_OFFSET) // FRAME_STEP + 1


def frame_times(count: int, window_start_s: float = 0.0) -> np.ndarray:
    """Центры кадров в секундах от начала записи."""
    return window_start_s + (FRAME_OFFSET / 2 + np.arange(count) * FRAME_STEP) / SAMPLE_RATE


def decode_powerset(logits: np.ndarray) -> np.ndarray:
    """
    (кадры, 7) логиты -> (кадры, 3) булева активность локальных говорящих.

    Softmax не нужен: argmax к нему инвариантен, а вероятности дальше нигде
    не используются.
    """
    return POWERSET[np.argmax(logits, axis=-1)]


def smooth_activity(
    active: np.ndarray,
    min_gap_s: float = 0.10,
    min_turn_s: float = 0.20,
) -> np.ndarray:
    """
    Убирает дребезг покадровой разметки: заклеивает короткие провалы внутри
    реплики и выбрасывает одиночные вспышки.

    Без этого обычный вдох посреди фразы разрезал бы реплику надвое, а
    случайный кадр на согласном давал бы «реплику» длиной 17 мс.
    """
    gap_frames = max(1, int(round(min_gap_s / FRAME_S)))
    turn_frames = max(1, int(round(min_turn_s / FRAME_S)))

    smoothed = active.copy()
    for column in range(smoothed.shape[1]):
        flags = smoothed[:, column]
        for start, end in _runs(~flags):           # закрытие: провалы
            if end - start < gap_frames and start > 0 and end < len(flags):
                flags[start:end] = True
        for start, end in _runs(flags):            # открытие: вспышки
            if end - start < turn_frames:
                flags[start:end] = False
    return smoothed


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Индексы непрерывных участков True как полуинтервалы [start, end)."""
    if not len(flags):
        return []
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def frames_to_turns(
    active: np.ndarray,
    window_start_s: float,
    limit: tuple[float, float],
) -> list[SpeechTurn]:
    """
    Покадровая активность -> реплики, обрезанные по доверенной зоне `limit`.

    Границы ставятся по краям кадров, а не по их центрам: реплика начинается
    за половину кадра до центра первого кадра и заканчивается через половину
    кадра после центра последнего.
    """
    low, high = limit
    turns: list[SpeechTurn] = []
    overlapped = active.sum(axis=1) > 1

    for local_id in range(active.shape[1]):
        for first, stop in _runs(active[:, local_id]):
            centers = frame_times(len(active), window_start_s)
            start = float(centers[first] - FRAME_S / 2)
            end = float(centers[stop - 1] + FRAME_S / 2)
            start, end = max(start, low), min(end, high)
            if end - start <= 1e-6:
                continue

            exclusive: list[tuple[float, float]] = []
            for ex_first, ex_stop in _runs(active[first:stop, local_id] & ~overlapped[first:stop]):
                ex_start = float(centers[first + ex_first] - FRAME_S / 2)
                ex_end = float(centers[first + ex_stop - 1] + FRAME_S / 2)
                ex_start, ex_end = max(ex_start, start), min(ex_end, end)
                if ex_end - ex_start > 1e-6:
                    exclusive.append((ex_start, ex_end))

            turns.append(SpeechTurn(
                start=start, end=end, local_id=local_id, exclusive=exclusive,
            ))

    turns.sort(key=lambda t: (t.start, t.end))
    return turns


def _compile_model(model_path: Path, device: str):
    """Единственное место, где создаётся исполняемая модель (шов для тестов)."""
    try:
        import openvino as ov
    except ImportError as e:
        raise SegmentationError(
            "openvino не установлен. Выполните: pip install -r requirements.txt"
        ) from e

    if not model_path.is_file():
        raise SegmentationError(
            f"Модель сегментации не найдена: {model_path}\n"
            "Скачайте её один раз командой: python export_model.py --segmentation-model"
        )

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(model_path.parent / ".ov_cache")})
    model = core.read_model(model_path)
    model.reshape({model.inputs[0].any_name: [1, 1, WINDOW_SAMPLES]})
    # На GPU плагин по умолчанию считает в fp16. Для сегментации это
    # заметно на границах: argmax по 7 powerset-классам иногда выбирает
    # другой класс, когда два почти равны (замерено против PyTorch-эталона:
    # в fp16 расходится ~0.09% кадро-меток, в fp32 — заметно меньше).
    # NPU принимает только fp16, там подсказка игнорируется.
    config = {"INFERENCE_PRECISION_HINT": "f32"} if device.upper().startswith("GPU") else {}
    try:
        compiled = core.compile_model(model, device, config)
    except Exception as e:
        raise SegmentationError(
            f"Не удалось скомпилировать модель сегментации на {device}: {e}\n"
            "Модель содержит двунаправленный LSTM; если устройство его не "
            "поддерживает, укажите другое в config.yaml → "
            "diarization.segmentation.device (например, \"CPU\")."
        ) from e

    # Все таймкоды реплик считаются из FRAME_OFFSET/FRAME_STEP. Если экспорт
    # модели окажется другим, границы поедут линейно и это будет выглядеть
    # как «сеть плохо размечает», а не как ошибка в константах. Дешевле
    # поймать сразу.
    produced = compiled.output(0).shape[1]
    expected = num_frames(WINDOW_SAMPLES)
    if abs(int(produced) - expected) > 1:
        raise SegmentationError(
            f"Неожиданная геометрия модели: она выдаёт {produced} кадров на окно "
            f"в {WINDOW_S:g} с, ожидалось {expected}. Константы FRAME_OFFSET="
            f"{FRAME_OFFSET} и FRAME_STEP={FRAME_STEP} не подходят к этому "
            "экспорту, все таймкоды были бы смещены."
        )
    return compiled


def infer_batch(compiled, inputs_list: list) -> list:
    """
    Прогоняет список входов через `compiled` асинхронной очередью OpenVINO
    вместо вызова `compiled(inputs)` по одному синхронно в цикле.

    Зачем: между синхронными вызовами NPU простаивает, пока CPU готовит
    следующий вход (softmax/argmax декодирования, fbank, интерполяция
    маски — своя арифметика на numpy, не NPU) — на профиле загрузки видна
    рваная полка 20-60% вместо стабильной. `AsyncInferQueue` держит
    несколько инференсов внахлёст (пул `InferRequest`), пока CPU готовит
    следующий вход параллельно уже идущему инференсу. Численно результат
    тот же (проверено: max|sync - async| = 0.0 на реальной NPU), это
    только про загрузку устройства.

    `inputs_list` — список входов в форме, которую принимает `compiled(...)`
    (список массивов на все входы модели), по одному элементу на вызов.
    Возвращает список первых выходов модели в том же порядке.

    На фейковых объектах в тестах (без настоящего OpenVINO CompiledModel)
    `AsyncInferQueue` сконструировать нельзя — pybind11 тут же поднимает
    TypeError, и это откат на прежний путь: синхронный вызов в цикле,
    тот же, что был до этой функции.
    """
    if not inputs_list:
        return []
    try:
        import openvino as ov
        queue = ov.AsyncInferQueue(compiled, jobs=0)
    except TypeError:
        output = compiled.output(0)
        return [compiled(inputs)[output] for inputs in inputs_list]

    results: list = [None] * len(inputs_list)
    errors: list[Exception] = []

    def _callback(request, idx):
        try:
            results[idx] = request.get_output_tensor(0).data.copy()
        except Exception as e:  # pragma: no cover — не должно случаться на живой модели
            errors.append(e)

    queue.set_callback(_callback)
    for i, inputs in enumerate(inputs_list):
        queue.start_async(inputs, userdata=i)
    queue.wait_all()

    if errors:
        raise errors[0]
    return results


def segment_speakers(
    audio: np.ndarray,
    model_dir: Path,
    device: str = "CPU",
    sample_rate: int = SAMPLE_RATE,
    min_gap_s: float = 0.10,
    min_turn_s: float = 0.20,
) -> SegmentationResult:
    """
    Размечает запись на реплики говорящих.

    Окна идут с перекрытием, но от каждого берётся только доверенная
    середина (см. TRIM_S), поэтому каждый кадр записи размечен ровно одним
    окном. Реплики, пересекающие стык доверенных зон, приходят двумя
    соседними кусками: локальные номера говорящих в разных окнах
    несопоставимы, поэтому склеивать их здесь было бы гаданием. Это
    безопасно — куски всё равно дают эмбеддинги одного голоса, попадают в
    один кластер, и `diarize()` склеивает соседние сегменты с одинаковой
    меткой уже после кластеризации.
    """
    compiled = _compile_model(Path(model_dir) / MODEL_FILENAME, device)
    output = compiled.output(0)

    audio_end = len(audio) / sample_rate
    turns: list[SpeechTurn] = []
    window_count = 0
    speech_frames = 0
    overlap_frames = 0

    for start_sample in range(0, max(1, len(audio)), STEP_SAMPLES):
        chunk = audio[start_sample: start_sample + WINDOW_SAMPLES]
        if len(chunk) == 0:
            break
        valid_samples = len(chunk)
        if valid_samples < WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, WINDOW_SAMPLES - valid_samples))

        try:
            logits = compiled([chunk.reshape(1, 1, -1).astype(np.float32)])[output][0]
        except Exception as e:
            raise SegmentationError(f"Ошибка инференса сегментации на {device}: {e}") from e

        active = smooth_activity(decode_powerset(logits), min_gap_s, min_turn_s)
        if valid_samples < WINDOW_SAMPLES:
            # Кадры, целиком лежащие в нулевом паддинге, разметке не подлежат.
            active[num_frames(valid_samples):] = False

        window_start = start_sample / sample_rate
        is_first = start_sample == 0
        is_last = start_sample + WINDOW_SAMPLES >= len(audio)
        low = window_start if is_first else window_start + TRIM_S
        high = audio_end if is_last else window_start + TRIM_S + STEP_S

        window_turns = frames_to_turns(active, window_start, (low, high))
        turns.extend(t for t in window_turns if t.duration >= min_turn_s)

        in_zone = (frame_times(len(active), window_start) >= low) & (
            frame_times(len(active), window_start) < high
        )
        speech_frames += int((active.any(axis=1) & in_zone).sum())
        overlap_frames += int(((active.sum(axis=1) > 1) & in_zone).sum())
        window_count += 1

        if is_last:
            break

    turns.sort(key=lambda t: (t.start, t.end))
    return SegmentationResult(
        turns=turns,
        device=device,
        window_count=window_count,
        speech_seconds=speech_frames * FRAME_S,
        overlap_seconds=overlap_frames * FRAME_S,
    )

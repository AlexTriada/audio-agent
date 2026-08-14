"""
Диаризация говорящих с нейросетевой частью на Intel NPU.

Эмбеддинги — WeSpeaker ECAPA-TDNN 512 (VoxCeleb, LM), публичная ONNX-модель,
исполняемая через OpenVINO на NPU. Кластеризация — агломеративная по
косинусной метрике, это обычная арифметика на CPU (никакой нейросети).

Границы реплик даёт `segment_npu` — ONNX-экспорт pyannote segmentation-3.0,
исполняемый тем же OpenVINO (`backend="neural"`). Пакет pyannote.audio при
этом не используется: он живёт на PyTorch, а нужна из него ровно одна
обученная модель, которая доступна отдельным ONNX-экспортом под лицензией
MIT и без токена HuggingFace. Так офлайн-сценарий и отсутствие torch в
рантайме сохраняются, а сегментация перестаёт быть энергетической.

Зачем это понадобилось, замер на реальной записи: при нарезке по
энергетическому VAD (`backend="energy"`) окна не выровнены по сменам
говорящего, окно на стыке реплик даёт смешанный эмбеддинг, и на записи с
быстрым обменом репликами появлялся лишний «третий говорящий», а границы
уезжали на секунды. Полный пайплайн pyannote здесь всё равно не
воспроизводится: агрегация вероятностей по перекрывающимся окнам заменена
разбиением на доверенные зоны, см. `segment_npu`.

Ключевые отличия от наивной реализации:
  * CMN обязателен (WeSpeaker обучался с cmn=True). Без него эмбеддинги
    сближаются и разные говорящие сливаются в один кластер.
  * CMN считается только по валидным кадрам, паддинг добавляется после.
  * Метка сегменту присваивается голосованием по всем перекрывающимся
    окнам, а не по одному ближайшему центру окна.
  * На GPU эмбеддинги считаются в fp32 принудительно: в fp16 по умолчанию
    точности не хватает и кластеризация путает шум с человеком (см.
    `_compile_model`).
  * Кластеризация опциональна в двух направлениях: `cluster_method="hdbscan"`
    (плотностная, без ручного порога — см. `src/cluster.py`) и `cohort_path`
    (AS-Norm — нормализация похожести относительно посторонних голосов, см.
    `src/asnorm.py`). Оба — не дефолт, включаются явно; какая комбинация
    реально лучше на конкретных записях, решает `scripts/eval_der.py`, а не
    предположение.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cluster import DEFAULT_THRESHOLD, cluster_speakers
from .fbank import fbank_for_npu
from .vad import VadResult

SAMPLE_RATE = 16000
# Окно эмбеддинга. 2.0 с — компромисс: короче падает качество вектора,
# длиннее — грубее временное разрешение на быстрых сменах говорящего.
WINDOW_S = 2.0
HOP_S = 0.75
# Число кадров fbank для окна 2.0 с при shift 10 мс и snip_edges:
# 1 + (32000 - 400) // 160 = 198. Вход NPU статический.
WINDOW_FRAMES = 198
MODEL_FILENAME = "voxceleb_ECAPA512_LM.onnx"

# pyannote/speaker-diarization-community-1 (CC-BY-4.0), эмбеддинг WeSpeakerResNet34
# — см. output/_pyannote_c1_eval/ и README про происхождение и лицензию.
# fbank — 80 mel, hamming (не povey — см. src/fbank.py window_type).
#
# Окно — не 5.0с (specifications.duration модели, это только длительность
# ТРЕНИРОВОЧНЫХ чанков), а 10.0с — окно сегментации (WINDOW_S в
# segment_npu.py). Настоящий pyannote-пайплайн кормит модель целым окном
# сегментации + маской активности говорящего (StatsPool взвешенно
# усредняет, чужие кадры получают вес 0) — не физической вырезкой
# exclusive-кусков, как ecapa-путь. См. output/_pyannote_c1_eval/ про то,
# как это было найдено (первая попытка с 5с-окнами и weights=None дала
# DER 13.1%, хуже дефолта — расследование показало эту причину).
COMMUNITY1_WINDOW_S = 10.0
COMMUNITY1_WINDOW_FRAMES = 998  # 1 + (160000 - 400) // 160
COMMUNITY1_MODEL_FILENAME = "embedding_resnet34_v2.onnx"
# WeSpeakerResNet34.min_num_samples — минимум сэмплов, нужный TSTP-пулингу
# (std() по кадрам). Их get_embeddings() считает min_num_frames = ceil(
# num_frames * min_num_samples / num_samples) = ceil(998*400/160000) = 3.
COMMUNITY1_EMBEDDING_MIN_SAMPLES = 400


class DiarizationError(RuntimeError):
    pass


@dataclass
class SpeakerSegment:
    start: float
    end: float
    speaker: str


@dataclass
class DiarizationResult:
    segments: list[SpeakerSegment]
    speaker_count: int
    device: str
    window_count: int
    note: str
    # Силуэт разделения: чем ближе к нулю, тем менее уверенно разделены
    # голоса. Показывается в отчёте, чтобы сомнительный результат был виден.
    confidence: float = 0.0
    # Заполняются только при backend="neural". Устройство сегментации может
    # отличаться от устройства эмбеддингов, и это должно быть видно: иначе
    # следующая отладка начнётся с неверного предположения о том, где что
    # считалось.
    segmentation_device: str = ""
    turn_count: int = 0
    overlap_seconds: float = 0.0


def _embedding_windows(
    runs: list[tuple[float, float]],
    min_span: float = 0.75,
) -> list[tuple[float, float]]:
    """
    Нарезает речевые интервалы на перекрывающиеся окна фиксированной длины.

    `min_span` — интервалы короче отбрасываются. При нейросетевой сегментации
    порог опускается: там короткий интервал — это осмысленная реплика вроде
    «ага», а не обрывок энергетического участка.

    Только для ecapa-пути: у community1 своя, принципиально другая сетка
    окон (плотная, с перекрытием 90% и весами вместо физической нарезки) —
    см. `src/segment_dense.py::dense_segment`.
    """
    windows: list[tuple[float, float]] = []
    for start, end in runs:
        if end - start < min_span:
            continue
        position = start
        while position + WINDOW_S <= end + 1e-6:
            windows.append((position, position + WINDOW_S))
            position += HOP_S
        # Хвост интервала: берём последнее окно с выравниванием по концу,
        # чтобы не терять реплику длиной, скажем, 2.4 с.
        if not windows or windows[-1][1] < end - 0.25:
            windows.append((max(start, end - WINDOW_S), end))
    return windows


def _compile_model(model_path: Path, device: str, window_frames: int = WINDOW_FRAMES, mel_bins: int = 80):
    try:
        import openvino as ov
    except ImportError as e:
        raise DiarizationError(
            "openvino не установлен. Выполните: pip install -r requirements.txt"
        ) from e

    if not model_path.is_file():
        raise DiarizationError(
            f"Модель эмбеддингов не найдена: {model_path}\n"
            "Скачайте её один раз командой: python export_model.py --speaker-model"
        )

    core = ov.Core()
    # Без CACHE_DIR NPU перекомпилирует граф модели с нуля при каждом
    # запуске; со второго запуска компиляция заменяется загрузкой готового
    # блоба с диска.
    core.set_property({"CACHE_DIR": str(model_path.parent / ".ov_cache")})
    model = core.read_model(model_path)
    # NPU требует статических форм. community1-модель имеет второй вход
    # (weights, взвешенный pooling) — тоже фиксируем форму, иначе NPU не
    # скомпилирует граф (у ecapa-модели один вход, цикл по остальным
    # входам просто не выполнится).
    reshape = {model.inputs[0].any_name: [1, window_frames, mel_bins]}
    if len(model.inputs) > 1:
        reshape[model.inputs[1].any_name] = [1, window_frames]
    model.reshape(reshape)

    # GPU-плагин по умолчанию считает в fp16, и для эмбеддингов говорящих
    # этой точности не хватает. Замер на реальной записи (2 человека,
    # 100 окон): в fp16 кластеризация выдавала 89 и 11 окон, причём во
    # «второго говорящего» попадали короткие обрывки-шум, а настоящий второй
    # участник растворялся в первом. В fp32 та же запись даёт 80 и 20 —
    # ровно то же, что на CPU. Разница ощутима потому, что решение принимается
    # по косинусному зазору порядка сотых, и его съедает погрешность fp16.
    # NPU считает в fp16 всегда (f32 он не принимает вовсе), но там замер
    # совпал с CPU, так что подсказка ставится только для GPU.
    config = {"INFERENCE_PRECISION_HINT": "f32"} if device.upper().startswith("GPU") else {}
    try:
        return core.compile_model(model, device, config)
    except Exception as e:
        raise DiarizationError(
            f"Не удалось скомпилировать модель эмбеддингов на {device}: {e}"
        ) from e


def _segments_from_turns(turns: list, kept: list[tuple[float, float]], labels) -> list[SpeakerSegment]:
    """
    Присваивает каждой реплике одну метку голосованием попавших в неё окон.

    Голос окна весит столько, сколько оно перекрывает реплику: короткий
    хвост на границе не должен решать судьбу всей реплики. Реплики без
    единого окна (слишком короткие для эмбеддинга) пропускаются — их
    закрывает `nearest_speaker` на этапе слияния с транскриптом.
    """
    segments: list[SpeakerSegment] = []
    for turn in turns:
        votes: Counter[int] = Counter()
        for (start, end), label in zip(kept, labels):
            overlap = min(turn.end, end) - max(turn.start, start)
            if overlap > 0:
                votes[int(label)] += overlap
        if not votes:
            continue
        name = f"SPEAKER_{votes.most_common(1)[0][0]:02d}"
        if segments and segments[-1].speaker == name and turn.start <= segments[-1].end + 0.1:
            segments[-1] = SpeakerSegment(segments[-1].start, max(segments[-1].end, turn.end), name)
        else:
            segments.append(SpeakerSegment(turn.start, turn.end, name))
    return segments


def _diarize_community1(
    audio: np.ndarray,
    speech: VadResult,
    model_dir: Path,
    device: str,
    num_speakers: int | None,
    max_speakers: int,
    sample_rate: int,
    segmentation_model_dir: Path | None,
    segmentation_device: str | None,
) -> DiarizationResult:
    """
    Гибрид: нейросети (сегментация, эмбеддинг) — наши, на NPU/GPU через
    OpenVINO, уже численно сверены с PyTorch-эталоном (сегментация 99.9%
    кадров, эмбеддинг 0.9999999 косинусная близость). Вся остальная
    математика (PLDA, VBx-кластеризация, Хэмминг-агрегация, сборка границ)
    — НЕ наш перенос на numpy, а прямой вызов настоящего кода
    `pyannote.audio` (Apache-2.0): у нашего ручного переноса, несмотря на
    то что каждый кусок по отдельности был проверен точно, итоговый DER
    всё равно расходился с эталоном (34.8% против 10.9%) — разрыв не
    нашли. Прямой вызов их кода снимает этот риск: она либо считает
    правильно (их же код), либо ошибка сразу видна как исключение.

    `torch`+`pyannote.audio` — реальная зависимость только для этой опции
    (`embedding_model="community1"`), нужен HuggingFace-токен
    (`huggingface-cli login`, приняты условия модели). Сама эта
    математика — не нейросеть, лёгкая, разница CPU/NPU для нее не важна.
    """
    try:
        from pyannote.core import SlidingWindow, SlidingWindowFeature
        from pyannote.audio import Pipeline
        from pyannote.audio.pipelines.utils.diarization import SpeakerDiarizationMixin
    except ImportError as e:
        raise DiarizationError(
            "embedding_model=\"community1\" требует torch и pyannote.audio: "
            "pip install torch pyannote.audio, и huggingface-cli login "
            "(с принятыми условиями pyannote/speaker-diarization-community-1)."
        ) from e

    # Загружаем их пайплайн один раз — не ради их эмбеддингов (те у нас свои,
    # на NPU/GPU через OpenVINO), а ради pipeline.clustering: готового
    # VBxClustering с уже подставленными калиброванными гиперпараметрами
    # (threshold=0.6, Fa=0.07, Fb=0.8 — в исходнике это Uniform(...)-заглушки,
    # реальные числа появляются только после Pipeline.from_pretrained).
    # Наш собственный посев (agglomerate) использовал другой алгоритм
    # (average linkage) вместо их scipy linkage(method="centroid") — это и
    # было последним расхождением, найденным при чтении их исходника.
    pyannote_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")

    from .segment_dense import DEFAULT_STEP_S, dense_segment
    from .segment_npu import SegmentationError, infer_batch

    if segmentation_model_dir is None:
        raise DiarizationError(
            "embedding_model=\"community1\" требует каталог модели сегментации "
            "(diarization.segmentation.model_dir в config.yaml)."
        )
    try:
        dense = dense_segment(
            audio, Path(segmentation_model_dir),
            device=segmentation_device or device, sample_rate=sample_rate,
            step_s=DEFAULT_STEP_S,
        )
    except SegmentationError as e:
        raise DiarizationError(str(e)) from e

    window = SlidingWindow(start=0.0, duration=COMMUNITY1_WINDOW_S, step=DEFAULT_STEP_S)
    segmentations = SlidingWindowFeature(dense.active.astype(np.float64), window)
    # Разрешение кадров сегментации (для Inference.aggregate внутри
    # speaker_count) — их настоящий `model.receptive_field`, не наш
    # FRAME_OFFSET/FRAME_S из segment_npu.py. Те константы посчитаны для
    # своих целей и на 1 сэмпл (62.5 мкс) расходятся с реальным receptive
    # field модели (990 против 991 сэмпла) — мелочь, но раз есть их
    # объект, нет смысла пересчитывать вручную и рисковать неточностью.
    frames = pyannote_pipeline._segmentation.model.receptive_field
    count = SpeakerDiarizationMixin.speaker_count(
        segmentations, frames, warm_up=(0.0, 0.0),
    )
    count.data = np.minimum(count.data, max_speakers).astype(np.int8)

    if int(count.data.sum()) == 0:
        return DiarizationResult(
            segments=[], speaker_count=0, device=device, window_count=dense.window_count,
            note="Речь не найдена (community1, плотная сегментация).",
        )

    model_path = Path(model_dir) / COMMUNITY1_MODEL_FILENAME
    compiled = _compile_model(model_path, device, window_frames=COMMUNITY1_WINDOW_FRAMES)

    window_samples = int(round(COMMUNITY1_WINDOW_S * sample_rate))
    seg_frame_times = frames.start + frames.duration / 2 + np.arange(dense.active.shape[1]) * frames.step
    fbank_frame_times = (np.arange(COMMUNITY1_WINDOW_FRAMES) * 0.010) + 0.0125
    min_clean_frames = math.ceil(
        COMMUNITY1_WINDOW_FRAMES * COMMUNITY1_EMBEDDING_MIN_SAMPLES / window_samples
    )

    # Сначала собираем ВСЕ входы (fbank + маска — своя арифметика на CPU),
    # потом одним проходом асинхронной очереди на NPU/GPU — не по одному
    # синхронному вызову на каждую пару (окно, локальный говорящий), где
    # устройство простаивало между вызовами, пока CPU готовил следующий вход.
    num_local = dense.active.shape[2]
    embeddings = np.full((dense.window_count, num_local, 256), np.nan, dtype=np.float64)
    pending_inputs: list = []
    pending_keys: list[tuple[int, int]] = []
    for w in range(dense.window_count):
        start_sample = int(round(dense.starts[w] * sample_rate))
        chunk = audio[start_sample: start_sample + window_samples]
        if len(chunk) < window_samples:
            chunk = np.pad(chunk, (0, window_samples - len(chunk)))
        features, valid = fbank_for_npu(chunk, COMMUNITY1_WINDOW_FRAMES, window_type="hamming")
        if valid < 40:
            continue
        # Кадры наложения (говорят двое сразу) исключаются из маски —
        # embedding_exclude_overlap в референсном pipeline; откат на полную
        # маску, если после исключения почти ничего не осталось. Локальные
        # говорящие без единого активного кадра остаются NaN — так же, как
        # у них (filter_embeddings ниже сам исключает NaN-эмбеддинги).
        overlapped = dense.active[w].sum(axis=1) > 1
        for local_id in range(num_local):
            full_mask = dense.active[w, :, local_id]
            if not full_mask.any():
                continue
            clean_mask = full_mask & ~overlapped
            mask = clean_mask if clean_mask.sum() > min_clean_frames else full_mask
            weights = np.interp(
                fbank_frame_times, seg_frame_times, mask.astype(np.float32),
                left=0.0, right=0.0,
            )[None, :].astype(np.float32)
            pending_inputs.append([features, weights])
            pending_keys.append((w, local_id))

    try:
        vectors = infer_batch(compiled, pending_inputs)
    except Exception as e:
        raise DiarizationError(f"Ошибка инференса эмбеддингов (community1) на {device}: {e}") from e

    for (w, local_id), vector in zip(pending_keys, vectors):
        vector = vector.reshape(-1)
        if np.all(np.isfinite(vector)):
            embeddings[w, local_id] = vector

    if np.sum(np.all(np.isfinite(embeddings), axis=-1)) < 2:
        return DiarizationResult(
            segments=[], speaker_count=0, device=device, window_count=dense.window_count,
            note="Недостаточно валидных окон для кластеризации (community1).",
        )

    # Их VBxClustering целиком: посев scipy linkage(method="centroid") +
    # порог, откалиброванный в их конфиге (0.6), затем VBx их же кодом.
    # Ни то ни другое здесь больше не переписывается вручную.
    min_clusters = int(num_speakers) if num_speakers is not None else 1
    max_clusters_eff = int(num_speakers) if num_speakers is not None else max_speakers
    hard_clusters, _, _ = pyannote_pipeline.clustering(
        embeddings=embeddings, segmentations=segmentations,
        num_clusters=int(num_speakers) if num_speakers is not None else None,
        min_clusters=min_clusters, max_clusters=max_clusters_eff,
    )

    # Глобально неактивные (окно, локальный говорящий) — в мусорный кластер,
    # как в их apply(): hard_clusters[inactive_speakers] = -2.
    inactive = np.sum(segmentations.data, axis=1) == 0
    hard_clusters[inactive] = -2

    # Их reconstruct() целиком, не наша нарезка по np.maximum/np.zeros:
    # в их коде неприсвоенные (окно, кластер) остаются NaN, а не 0, и это
    # не деталь — to_diarization ниже, через Inference.aggregate(missing=0.0),
    # трактует NaN («это окно не голосует по этому кластеру») иначе, чем 0
    # («это окно утверждает, что кластер здесь неактивен»). Наша версия с
    # np.zeros молча голосовала 0 за каждый неприсвоенный кластер в каждом
    # окне — систематическая ошибка, не совпадающая с их поведением.
    discrete = pyannote_pipeline.reconstruct(segmentations, hard_clusters, count)

    # Финальная бинаризация — тоже их код (`to_annotation` -> `Binarize`),
    # не ручная нарезка по кадрам. Ручная версия отличалась двумя вещами,
    # каждая из которых стоила точности: (1) склеивала паузы до 0.3 с, тогда
    # как min_duration_off у них 0.0 — каждая склейка это ложная тревога на
    # месте настоящей паузы; (2) считала границу как «номер кадра x шаг»,
    # а у них время кадра — его ЦЕНТР (FRAME_OFFSET/2 + i*FRAME_STEP), то
    # есть все границы уезжали на ~31 мс.
    annotation = SpeakerDiarizationMixin.to_annotation(
        discrete,
        min_duration_on=0.0,
        min_duration_off=float(pyannote_pipeline.segmentation.min_duration_off),
    )
    segments = [
        SpeakerSegment(float(turn.start), float(turn.end), f"SPEAKER_{int(label):02d}")
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda s: s.start)

    speaker_count_found = len(set(s.speaker for s in segments))
    valid_embeddings = int(np.sum(np.all(np.isfinite(embeddings), axis=-1)))
    return DiarizationResult(
        segments=segments,
        speaker_count=speaker_count_found,
        device=device,
        window_count=valid_embeddings,
        note=(
            "Плотная сегментация + WeSpeakerResNet34 "
            "(pyannote/speaker-diarization-community-1, CC-BY-4.0) "
            f"на {device} (OpenVINO); PLDA/VBx/реконструкция — настоящий код "
            "pyannote.audio (Apache-2.0), не наш перенос."
        ),
        confidence=0.0,
        segmentation_device=dense.device,
        turn_count=len(segments),
        overlap_seconds=0.0,
    )


def diarize(
    audio: np.ndarray,
    speech: VadResult,
    model_dir: Path,
    device: str = "NPU",
    num_speakers: int | None = None,
    max_speakers: int = 6,
    sample_rate: int = SAMPLE_RATE,
    threshold: float = DEFAULT_THRESHOLD,
    backend: str = "energy",
    segmentation_model_dir: Path | None = None,
    segmentation_device: str | None = None,
    min_turn_s: float = 0.20,
    min_gap_s: float = 0.10,
    cluster_method: str = "agglomerative",
    use_umap: bool = False,
    cohort_path: Path | None = None,
    as_norm_threshold: float | None = None,
    embedding_model: str = "ecapa",
) -> DiarizationResult:
    """
    Возвращает интервалы говорящих. Нейросетевой инференс — на `device` (NPU).

    `backend` определяет, откуда берутся интервалы под нарезку на окна
    эмбеддинга:

    * `energy` — речевые участки энергетического VAD. Дёшево и не требует
      второй модели, но границы участков отвечают на вопрос «здесь есть
      речь?», а не «здесь сменился говорящий?»: окно спокойно захватывает
      конец реплики одного человека и начало реплики другого, эмбеддинг
      получается смесью двух голосов, и смена не обнаруживается.
    * `neural` — реплики от `segment_npu` (pyannote segmentation-3.0). Сетка
      окон сбрасывается на каждой смене говорящего, поэтому эмбеддинг
      считается по аудио одного голоса. Дополнительно известно, где голоса
      накладываются, — такие куски в эмбеддинг не попадают.

    Значение по умолчанию — `energy`, чтобы уже существующие вызовы вели себя
    как раньше; продуктовое значение задаётся в config.yaml.

    `embedding_model` — `"ecapa"` (дефолт, WeSpeaker ECAPA-TDNN 512, как и
    раньше) или `"community1"` (честный порт всего конвейера
    pyannote/speaker-diarization-community-1, CC-BY-4.0 — плотная
    сегментация, взвешенные эмбеддинги, VBx, Хэмминг-реконструкция; см.
    `_diarize_community1`, `src/segment_dense.py`, `models/community1/`).
    Даёт заметно лучший DER на AMI (10.9% у PyTorch-эталона против 12.6%
    у нашего дефолта — см. README). При `embedding_model="community1"`
    остальные параметры этой функции, специфичные для ecapa-пути
    (`backend`, `min_turn_s`, `threshold`, `cluster_method`, `use_umap`,
    `cohort_path` и т.д.), не используются — весь конвейер отдельный,
    вплоть до кластеризации (их же `VBxClustering`, откалиброванная под
    community1, см. `_diarize_community1`).
    """
    if embedding_model == "community1":
        return _diarize_community1(
            audio, speech, model_dir, device, num_speakers, max_speakers,
            sample_rate, segmentation_model_dir, segmentation_device,
        )

    model_path = Path(model_dir) / MODEL_FILENAME
    embed_window_frames = WINDOW_FRAMES
    fbank_window_type = "povey"
    compiled = _compile_model(model_path, device, window_frames=embed_window_frames)
    output = compiled.output(0)

    turns: list = []
    seg_device = ""
    overlap_seconds = 0.0
    if backend == "neural":
        from .segment_npu import SegmentationError, segment_speakers

        if segmentation_model_dir is None:
            raise DiarizationError(
                "Для backend=neural нужен каталог модели сегментации "
                "(diarization.segmentation.model_dir в config.yaml)."
            )
        try:
            segmentation = segment_speakers(
                audio, Path(segmentation_model_dir),
                device=segmentation_device or device,
                sample_rate=sample_rate, min_gap_s=min_gap_s, min_turn_s=min_turn_s,
            )
        except SegmentationError as e:
            raise DiarizationError(str(e)) from e
        turns = segmentation.turns
        seg_device = segmentation.device
        overlap_seconds = segmentation.overlap_seconds

        # Сегментация может деградировать молча, без исключения: при нехватке
        # памяти устройства (например, если Whisper уже занял iGPU целиком)
        # inference возвращает почти пустую разметку вместо ошибки. Сверяемся
        # с VAD: он меряет речь совсем другим способом, поэтому сильное
        # расхождение вниз означает, что верить разметке нельзя.
        if speech.speech_seconds > 1.0 and segmentation.speech_seconds < 0.5 * speech.speech_seconds:
            raise DiarizationError(
                f"Сегментация на {seg_device} нашла всего "
                f"{segmentation.speech_seconds:.1f} с речи против {speech.speech_seconds:.1f} с "
                "по энергетическому VAD — разметка почти пустая.\n"
                "Обычно это нехватка памяти устройства: если на нём уже "
                "исполняется Whisper, укажите для сегментации другое устройство "
                "в config.yaml → diarization.segmentation.device (например, "
                "\"NPU\" или \"CPU\")."
            )
        # Окна берутся из кусков без наложения голосов: на наложении
        # эмбеддинг смешивает говорящих и только портит кластеризацию.
        intervals = [span for turn in turns for span in (turn.exclusive or [(turn.start, turn.end)])]
    else:
        intervals = list(speech.runs)

    # Окна нарезаются внутри каждого интервала отдельно, чтобы ни одно
    # окно не пересекало границу реплики.
    min_span = 0.45 if backend == "neural" else 0.75
    windows = [w for interval in intervals for w in _embedding_windows([interval], min_span)]
    if len(windows) < 2:
        return DiarizationResult(
            segments=[SpeakerSegment(r[0], r[1], "SPEAKER_00") for r in speech.runs],
            speaker_count=1 if speech.runs else 0,
            device=device,
            window_count=len(windows),
            note="Слишком мало речи для разделения говорящих: всё отнесено к одному спикеру.",
        )

    vectors = []
    kept = []
    for start, end in windows:
        chunk = audio[int(start * sample_rate): int(end * sample_rate)]
        if len(chunk) < int(min_span * sample_rate):
            continue
        features, valid = fbank_for_npu(chunk, embed_window_frames, window_type=fbank_window_type)
        if valid < 40:  # < ~0.4 с полезного сигнала
            continue
        try:
            vector = compiled([features])[output].reshape(-1)
        except Exception as e:
            raise DiarizationError(f"Ошибка инференса эмбеддингов на {device}: {e}") from e
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-9:
            continue
        vectors.append(vector / norm)
        kept.append((start, end))

    if len(vectors) < 2:
        return DiarizationResult(
            segments=[SpeakerSegment(r[0], r[1], "SPEAKER_00") for r in speech.runs],
            speaker_count=1 if speech.runs else 0,
            device=device,
            window_count=len(vectors),
            note="Недостаточно валидных окон для кластеризации: всё отнесено к одному спикеру.",
        )

    cohort = None
    effective_threshold = threshold
    if cohort_path is not None:
        if not Path(cohort_path).is_file():
            raise DiarizationError(
                f"Когорта для AS-Norm не найдена: {cohort_path}\n"
                "Постройте её один раз: python scripts/build_cohort.py"
            )
        cohort = np.load(cohort_path)
        if as_norm_threshold is not None:
            effective_threshold = as_norm_threshold

    if cluster_method not in ("agglomerative", "hdbscan"):
        raise DiarizationError(
            f"Неизвестный cluster_method={cluster_method!r}: ecapa-путь "
            "поддерживает только \"agglomerative\" и \"hdbscan\"."
        )

    labels, confidence = cluster_speakers(
        np.asarray(vectors), max_speakers, num_speakers, threshold=effective_threshold,
        method=cluster_method, use_umap=use_umap, cohort=cohort,
    )

    if backend == "neural":
        # Одна метка на реплику: за неё голосуют все попавшие внутрь окна
        # пропорционально своей длительности. Так граница сегмента — это
        # граница, найденная сетью, а не край случайного окна, и одно
        # ошибочное окно не может перебить остальные.
        segments = _segments_from_turns(turns, kept, labels)
    else:
        # Окна перекрываются, поэтому соседние окна одного спикера склеиваются
        # в непрерывные интервалы.
        segments = []
        for (start, end), label in zip(kept, labels):
            name = f"SPEAKER_{int(label):02d}"
            if segments and segments[-1].speaker == name and start <= segments[-1].end + 1e-6:
                segments[-1] = SpeakerSegment(segments[-1].start, max(segments[-1].end, end), name)
            else:
                segments.append(SpeakerSegment(start, end, name))

    speaker_count = len(set(s.speaker for s in segments))
    if backend == "neural":
        note = (
            f"pyannote segmentation-3.0 на {seg_device} (реплик: {len(turns)}, "
            f"наложение речи: {overlap_seconds:.1f} с) + WeSpeaker ECAPA-TDNN 512 "
            f"на {device}; CMN включён; кластеризация — косинусная агломеративная "
            "(обычная арифметика на CPU)."
        )
    else:
        note = (
            f"энергетический VAD + WeSpeaker ECAPA-TDNN 512 на {device}; CMN включён; "
            "кластеризация — косинусная агломеративная (обычная арифметика на CPU)."
        )
    return DiarizationResult(
        segments=segments,
        speaker_count=speaker_count,
        device=device,
        window_count=len(vectors),
        note=note,
        confidence=confidence,
        segmentation_device=seg_device,
        turn_count=len(turns),
        overlap_seconds=overlap_seconds,
    )


def majority_speaker(start: float, end: float, segments: list[SpeakerSegment]) -> str | None:
    """Спикер сегмента по суммарному перекрытию (не по ближайшему центру)."""
    totals: Counter[str] = Counter()
    for seg in segments:
        overlap = min(end, seg.end) - max(start, seg.start)
        if overlap > 0:
            totals[seg.speaker] += overlap
    if not totals:
        return None
    return totals.most_common(1)[0][0]


def nearest_speaker(start: float, end: float, segments: list[SpeakerSegment]) -> str | None:
    """
    Ближайший по времени говорящий, если перекрытия вообще нет.

    Реплики короче ~0.75 с не получают окно эмбеддинга (см.
    `_embedding_windows`), поэтому `majority_speaker` для них всегда вернёт
    None — там физически нечего голосовать. Такая реплика почти наверняка
    принадлежит тому, кто говорит прямо перед или сразу после неё, а не
    третьему безымянному голосу, так что вместо «неизвестно» логичнее взять
    говорящего с ближайшей границей по времени.
    """
    best: tuple[float, str] | None = None
    for seg in segments:
        gap = max(0.0, seg.start - end, start - seg.end)
        if best is None or gap < best[0]:
            best = (gap, seg.speaker)
    return best[1] if best else None

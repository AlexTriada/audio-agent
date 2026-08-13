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


def _compile_model(model_path: Path, device: str):
    try:
        import openvino as ov
    except ImportError as e:
        raise DiarizationError(
            "openvino не установлен. Выполните: pip install -r requirements.txt"
        ) from e

    if not model_path.is_file():
        raise DiarizationError(
            f"Модель WeSpeaker не найдена: {model_path}\n"
            "Скачайте её один раз командой: python export_model.py --speaker-model"
        )

    core = ov.Core()
    # Без CACHE_DIR NPU перекомпилирует граф модели с нуля при каждом
    # запуске; со второго запуска компиляция заменяется загрузкой готового
    # блоба с диска.
    core.set_property({"CACHE_DIR": str(model_path.parent / ".ov_cache")})
    model = core.read_model(model_path)
    # NPU требует статических форм.
    model.reshape({model.inputs[0].any_name: [1, WINDOW_FRAMES, 80]})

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
    """
    model_path = Path(model_dir) / MODEL_FILENAME
    compiled = _compile_model(model_path, device)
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

    # Окна нарезаются внутри каждого интервала отдельно, чтобы ни одно окно
    # не пересекало границу реплики.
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

    vectors: list[np.ndarray] = []
    kept: list[tuple[float, float]] = []
    for start, end in windows:
        chunk = audio[int(start * sample_rate): int(end * sample_rate)]
        if len(chunk) < int(min_span * sample_rate):
            continue
        features, valid = fbank_for_npu(chunk, WINDOW_FRAMES)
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

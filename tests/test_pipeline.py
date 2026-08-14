"""
Тесты частей пайплайна, не требующих ни NPU, ни скачанных моделей.

Запуск:  python -m pytest tests -q      (или: python tests/test_pipeline.py)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.diarize_npu as diarize_module  # noqa: E402
import src.segment_dense as dense_module  # noqa: E402
import src.segment_npu as segment_module  # noqa: E402
from src.asr_npu import ASRSegment, drop_degenerate_repeats, is_usable_text  # noqa: E402
from src.cluster import (  # noqa: E402
    agglomerate,
    cluster_speakers,
    cosine_distances,
    merge_to_k,
    silhouette,
)
from src.asnorm import as_norm_similarity  # noqa: E402
from src.der import compute_der  # noqa: E402
from src.diarize_npu import SpeakerSegment, majority_speaker  # noqa: E402
from src.export_formats import write_all  # noqa: E402
from src.fbank import apply_cmn, compute_fbank, fbank_for_npu  # noqa: E402
from src.infographic import generate_report  # noqa: E402
from src.merge import assign_speakers, compute_speaker_stats  # noqa: E402
from src.vad import VadConfig, clamp_to_speech, detect_speech  # noqa: E402

RATE = 16000


def _tone(duration_s: float, freq: float, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(int(RATE * duration_s)) / RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(duration_s: float, amplitude: float = 0.0002) -> np.ndarray:
    rng = np.random.default_rng(1)
    return (amplitude * rng.standard_normal(int(RATE * duration_s))).astype(np.float32)


# --------------------------------------------------------------------- VAD

def test_vad_finds_speech_and_ignores_silence():
    audio = np.concatenate([_silence(1.0), _tone(2.0, 200), _silence(1.5), _tone(1.5, 300), _silence(1.0)])
    result = detect_speech(audio, VadConfig())

    assert len(result.runs) == 2, f"ожидалось 2 участка, получено {len(result.runs)}"
    assert abs(result.runs[0][0] - 1.0) < 0.2
    assert abs(result.runs[0][1] - 3.0) < 0.2
    assert 0.3 < result.speech_ratio < 0.7


def test_vad_rejects_pure_silence():
    assert detect_speech(_silence(5.0), VadConfig()).runs == []


def test_vad_works_when_speech_dominates():
    """
    Регрессия: запись без заметных пауз.

    Оценка фона по нижнему перцентилю попадает в саму речь, порог уезжает
    выше речевого уровня, и VAD не находит ничего — а значит все сегменты
    ASR отбрасываются как «без опоры на речь». Ограничение порога снизу
    относительно пикового уровня удерживает его в рабочем диапазоне.
    """
    audio = np.concatenate([
        _tone(3.0, 180), _silence(0.4), _tone(3.0, 900),
        _silence(0.4), _tone(3.0, 180),
    ])
    result = detect_speech(audio, VadConfig())
    assert len(result.runs) == 3, f"ожидалось 3 участка, получено {len(result.runs)}"
    assert result.speech_ratio > 0.8


def test_vad_handles_loud_background_noise():
    """Шумный фон не должен целиком признаваться речью."""
    rng = np.random.default_rng(3)
    noise = (0.01 * rng.standard_normal(RATE * 4)).astype(np.float32)
    audio = np.concatenate([noise, _tone(2.0, 300), noise])
    result = detect_speech(audio, VadConfig())
    assert 1 <= len(result.runs) <= 2
    assert result.speech_ratio < 0.55


def test_clamp_drops_segment_without_speech():
    runs = [(10.0, 12.0)]
    # Классическая галлюцинация: длинный сегмент в тишине.
    assert clamp_to_speech(0.0, 8.0, runs) is None


def test_clamp_narrows_inflated_segment():
    runs = [(5.0, 7.0)]
    bounds = clamp_to_speech(5.0, 25.0, runs)
    assert bounds is None or bounds[1] - bounds[0] <= 2.5


# --------------------------------------------------------------- ASR guards

def test_is_usable_text():
    assert is_usable_text("привет")
    assert not is_usable_text("")
    assert not is_usable_text("...")
    assert not is_usable_text(" ")
    # Настоящая речь не удаляется, даже если похожа на типовую вставку.
    assert is_usable_text("Спасибо за просмотр")


def test_drop_degenerate_repeats():
    segments = [ASRSegment(float(i), float(i) + 1, "Нету.") for i in range(8)]
    kept, dropped = drop_degenerate_repeats(segments)
    assert len(kept) == 2
    assert len(dropped) == 6


def test_keeps_distinct_and_long_text():
    segments = [
        ASRSegment(0, 1, "Да."),
        ASRSegment(1, 2, "Нет."),
        ASRSegment(2, 5, "Это достаточно длинное предложение, которое повторяться не должно."),
        ASRSegment(5, 8, "Это достаточно длинное предложение, которое повторяться не должно."),
    ]
    kept, _ = drop_degenerate_repeats(segments)
    assert len(kept) == 4


# ------------------------------------------------------------------- fbank

def test_fbank_shape_and_finiteness():
    features = compute_fbank(_tone(2.0, 200))
    # 2 с при shift 10 мс, snip_edges: 1 + (32000-400)//160 = 198
    assert features.shape == (198, 80)
    assert np.isfinite(features).all()


def test_cmn_zero_means_over_valid_frames():
    features = compute_fbank(_tone(2.0, 200))
    normalized = apply_cmn(features)
    assert np.abs(normalized.mean(axis=0)).max() < 1e-3


def test_fbank_for_npu_pads_and_reports_valid():
    tensor, valid = fbank_for_npu(_tone(0.5, 200), target_frames=198)
    assert tensor.shape == (1, 198, 80)
    assert 0 < valid < 198
    # Паддинг остаётся нулевым, а валидная часть — нет.
    assert np.allclose(tensor[0, valid:], 0.0)
    assert not np.allclose(tensor[0, :valid], 0.0)


def test_cmn_uses_only_valid_frames():
    """Среднее должно считаться по речи, а не по нулям паддинга."""
    tensor, valid = fbank_for_npu(_tone(0.5, 200), target_frames=198)
    assert np.abs(tensor[0, :valid].mean(axis=0)).max() < 1e-3


def test_different_tones_give_different_features():
    a = apply_cmn(compute_fbank(_tone(2.0, 180)))
    b = apply_cmn(compute_fbank(_tone(2.0, 900)))
    assert np.abs(a - b).mean() > 0.1


# -------------------------------------------------------------- clustering

def _blobs(centers: np.ndarray, per_center: int, spread: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = []
    for center in centers:
        noise = spread * rng.standard_normal((per_center, len(center)))
        block = center[None, :] + noise
        points.append(block / np.linalg.norm(block, axis=1, keepdims=True))
    return np.vstack(points)


def test_cluster_finds_two_speakers():
    centers = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vectors = _blobs(centers, 10, 0.05)
    labels, _ = cluster_speakers(vectors, max_speakers=6)
    assert len(set(labels)) == 2
    # Каждая половина должна оказаться в своём кластере.
    assert len(set(labels[:10])) == 1
    assert len(set(labels[10:])) == 1
    assert labels[0] != labels[10]


def test_cluster_finds_three_speakers():
    centers = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    labels, _ = cluster_speakers(_blobs(centers, 8, 0.05), max_speakers=6)
    assert len(set(labels)) == 3


def test_cluster_reports_single_speaker_when_no_structure():
    """Один говорящий не должен разъезжаться на выдуманных двух."""
    centers = np.array([[1.0, 0.0, 0.0]])
    labels, _ = cluster_speakers(_blobs(centers, 20, 0.05), max_speakers=6)
    assert len(set(labels)) == 1


def test_cluster_respects_explicit_num_speakers():
    centers = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    labels, _ = cluster_speakers(_blobs(centers, 8, 0.05), num_speakers=2)
    assert len(set(labels)) == 2


def test_merge_to_k_dissolves_noise_not_a_real_voice():
    """
    Регрессия по замеру на реальной записи: два похожих голоса ближе друг к
    другу, чем к постороннему шуму, поэтому слияние строго по ближайшим
    центроидам растворяло второго участника в первом, а «вторым говорящим»
    оставляло несколько окон шума. Здесь A и B намеренно ближе друг к другу
    (расстояние ~0.4), чем к шуму (~1.0), и при k=2 обязаны уцелеть оба.
    """
    voice_a = _blobs(np.array([[1.0, 0.0, 0.0]]), 60, 0.02, seed=1)
    voice_b = _blobs(np.array([[0.6, 0.8, 0.0]]), 20, 0.02, seed=2)
    noise = _blobs(np.array([[0.0, 0.0, 1.0]]), 4, 0.02, seed=3)

    vectors = np.vstack([voice_a, voice_b, noise])
    labels = np.array([0] * 60 + [1] * 20 + [2] * 4)
    merged = merge_to_k(vectors, labels, 2)

    assert len(set(merged.tolist())) == 2
    assert len(set(merged[:60].tolist())) == 1, "голос A не должен разъезжаться"
    assert len(set(merged[60:80].tolist())) == 1, "голос B не должен разъезжаться"
    assert merged[0] != merged[60], "A и B — разные люди, их нельзя сливать"


def test_merge_to_k_merges_nearest_when_all_clusters_are_large():
    """Когда все кластеры сопоставимы по размеру, решает близость."""
    near_a = _blobs(np.array([[1.0, 0.0, 0.0]]), 20, 0.02, seed=1)
    near_b = _blobs(np.array([[0.6, 0.8, 0.0]]), 20, 0.02, seed=2)
    far = _blobs(np.array([[0.0, 0.0, 1.0]]), 20, 0.02, seed=3)

    vectors = np.vstack([near_a, near_b, far])
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)
    merged = merge_to_k(vectors, labels, 2)

    assert len(set(merged.tolist())) == 2
    assert merged[0] == merged[20], "ближайшая пара должна слиться"
    assert merged[0] != merged[40], "дальний кластер остаётся отдельным"


def test_hdbscan_finds_two_speakers():
    centers = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vectors = _blobs(centers, 15, 0.03)
    labels, _ = cluster_speakers(vectors, method="hdbscan")
    assert len(set(labels.tolist())) == 2
    assert len(set(labels[:15].tolist())) == 1
    assert len(set(labels[15:].tolist())) == 1
    assert labels[0] != labels[15]
    assert -1 not in labels, "шумных меток после _reassign_noise быть не должно"


def test_hdbscan_reassigns_noise_to_nearest_cluster():
    """Явный выброс, который HDBSCAN пометит шумом (-1), не должен пропасть."""
    from src.cluster import _reassign_noise

    centers = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vectors = _blobs(centers, 15, 0.02)
    # Один вектор далеко от обоих кластеров, но ближе к первому.
    outlier = np.array([[0.9, 0.1, 0.3]])
    outlier /= np.linalg.norm(outlier)
    vectors = np.vstack([vectors, outlier])

    labels = np.array([0] * 15 + [1] * 15 + [-1])
    reassigned = _reassign_noise(vectors, labels)
    assert -1 not in reassigned
    assert reassigned[-1] == 0, "выброс ближе к первому кластеру (0.9,0.1,0.3 ~ (1,0,0))"


def test_hdbscan_respects_num_speakers():
    centers = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    vectors = _blobs(centers, 15, 0.03)
    labels, _ = cluster_speakers(vectors, method="hdbscan", num_speakers=2)
    assert len(set(labels.tolist())) == 2


# ------------------------------------------------------------- AS-Norm

def test_as_norm_reduces_score_for_generic_voice():
    """
    Ключевое свойство метода: при РАВНОЙ сырой косинусной похожести к
    третьему вектору голос, типичный для когорты (близко к её центру),
    должен получить меньшую AS-нормализованную похожесть, чем голос,
    непохожий на когорту, — потому что для типичного голоса эта похожесть
    ничего не выделяет (она на уровне его обычного сходства со всеми), а
    для нетипичного — это заметный всплеск относительно его обычного фона.
    """
    cohort = _blobs(np.array([[1.0, 0.0, 0.0]]), 60, 0.05, seed=7)

    generic = np.array([1.0, 0.0, 0.0])          # типичен для когорты
    distinctive = np.array([0.0, 1.0, 0.0])       # далёк от когорты
    third = np.array([1.0, 1.0, 0.0])
    third /= np.linalg.norm(third)

    vectors = np.vstack([generic, distinctive, third])
    raw_generic_third = float(vectors[0] @ vectors[2])
    raw_distinctive_third = float(vectors[1] @ vectors[2])
    assert abs(raw_generic_third - raw_distinctive_third) < 1e-6, \
        "сырая похожесть должна совпадать по построению — иначе тест не о том"

    normed = as_norm_similarity(vectors, cohort, top_n=60)
    assert normed[0, 2] < normed[1, 2], \
        "типичный голос должен получить меньшую AS-норм похожесть при равной сырой"


def test_as_norm_symmetric():
    cohort = _blobs(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]), 20, 0.1, seed=2)
    vectors = _blobs(np.array([[1.0, 0, 0], [0, 1.0, 0]]), 5, 0.1, seed=3)
    normed = as_norm_similarity(vectors, cohort)
    assert np.allclose(normed, normed.T), "формула усредняет обе стороны — должно быть точно симметрично"


def test_cluster_handles_more_points_than_fit_limit():
    """Длинная запись: подвыборка для подбора + назначение по центроидам."""
    centers = np.array([[1.0, 0.0], [0.0, 1.0]])
    vectors = _blobs(centers, 400, 0.05)  # 800 > MAX_FIT_POINTS
    labels, _ = cluster_speakers(vectors, max_speakers=4)
    assert len(labels) == 800
    assert len(set(labels)) == 2
    assert len(set(labels[:400])) == 1
    assert len(set(labels[400:])) == 1


def test_max_speakers_cap_is_enforced():
    """Потолок числа говорящих важнее порога расстояния."""
    centers = np.eye(5)
    labels, _ = cluster_speakers(_blobs(centers, 6, 0.03), max_speakers=2)
    assert len(set(labels)) == 2


def test_agglomerate_stops_at_threshold():
    centers = np.array([[1.0, 0.0], [0.0, 1.0]])
    distances = cosine_distances(_blobs(centers, 6, 0.02))
    # Порог ниже межкластерного расстояния (~1.0) — слияния не происходит.
    assert len(set(agglomerate(distances, threshold=0.5))) == 2
    # Порог выше — всё сливается в один кластер.
    assert len(set(agglomerate(distances, threshold=1.5))) == 1


def test_tiny_indistinct_cluster_is_absorbed():
    """
    Регрессия по замеру на реальной записи: порог расстояния выделял, помимо
    двух настоящих голосов, кластеры по 2 окна на расстоянии чуть выше порога
    и с той же высотой голоса. В отчёте это давало «4 говорящих».
    """
    main_a = _blobs(np.array([[1.0, 0.0, 0.0]]), 20, 0.03, seed=1)
    main_b = _blobs(np.array([[0.0, 1.0, 0.0]]), 20, 0.03, seed=2)
    # Два окна чуть в стороне от первого голоса, но не отдельный человек.
    stray = _blobs(np.array([[0.80, 0.60, 0.0]]), 2, 0.01, seed=3)

    vectors = np.vstack([main_a, main_b, stray])
    labels, _ = cluster_speakers(vectors, max_speakers=6, threshold=0.55)
    assert len(set(labels)) == 2, f"ожидалось 2 говорящих, получено {len(set(labels))}"
    # Мусорные окна не выброшены, а присоединены к одному из голосов.
    assert len(labels) == 42


def test_tiny_but_distinct_cluster_is_kept():
    """
    Обратная регрессия: на реальной записи второй участник дал ровно одно
    окно, но на расстоянии 0.718 и с разницей основного тона 72 Гц.
    Поглотить его только за малый размер — потерять человека из разговора.
    """
    main = _blobs(np.array([[1.0, 0.0, 0.0]]), 20, 0.03, seed=1)
    lone = _blobs(np.array([[0.0, 0.0, 1.0]]), 1, 0.01, seed=4)

    vectors = np.vstack([main, lone])
    labels, _ = cluster_speakers(vectors, max_speakers=6, threshold=0.55)
    assert len(set(labels)) == 2, "одинокий, но явно другой голос был поглощён"
    assert labels[-1] != labels[0]


def test_explicit_num_speakers_disables_absorption():
    """Явное указание числа говорящих важнее эвристики поглощения."""
    main = _blobs(np.array([[1.0, 0.0, 0.0]]), 20, 0.03, seed=1)
    stray = _blobs(np.array([[0.80, 0.60, 0.0]]), 2, 0.01, seed=3)
    labels, _ = cluster_speakers(np.vstack([main, stray]), num_speakers=2)
    assert len(set(labels)) == 2


def test_silhouette_prefers_correct_split():
    centers = np.array([[1.0, 0.0], [0.0, 1.0]])
    vectors = _blobs(centers, 10, 0.03)
    distances = cosine_distances(vectors)
    good = np.array([0] * 10 + [1] * 10)
    bad = np.array(([0] * 5 + [1] * 5) * 2)
    assert silhouette(distances, good) > silhouette(distances, bad)


# ------------------------------------------------- диаризация целиком (мок NPU)

class _FakeCompiled:
    """
    Подменяет скомпилированную модель OpenVINO.

    Мок воспроизводит КОНТРАКТ экстрактора эмбеддингов, а не его внутреннюю
    арифметику: один и тот же голос даёт близкие векторы, разные голоса —
    далёкие. Идентичность выводится из доминирующего мел-бина окна.

    Так и должно быть: подставлять сюда «похожие на настоящие» числа
    бессмысленно, потому что порог 0.55 откалиброван под геометрию
    пространства ECAPA, которую мок не воспроизводит. Этот тест проверяет
    обвязку — нарезку окон, CMN, нормировку, кластеризацию, склейку
    интервалов, — а не калибровку порога.
    """
    def output(self, _index):
        return "out"

    def __call__(self, inputs):
        features = np.asarray(inputs[0])[0]     # (frames, 80)
        valid = features[np.abs(features).sum(axis=1) > 1e-6]
        profile = (valid if len(valid) else features).mean(axis=0)

        # Грубое бинирование пика спектра: соседние окна одного тона могут
        # дать соседние мел-бины, и без огрубления «голос» распадался бы.
        identity = (int(np.argmax(profile)) // 8) % 8
        vector = np.zeros(32, dtype=np.float32)
        vector[identity] = 1.0
        # Небольшой разброс внутри «голоса», как у настоящего экстрактора.
        vector += 0.02 * np.sin(np.arange(32) + float(profile[:1].sum()))
        return {"out": vector.reshape(1, -1)}


def test_diarization_pipeline_separates_two_voices(monkeypatch=None):
    original = diarize_module._compile_model
    diarize_module._compile_model = lambda path, device, **kwargs: _FakeCompiled()
    try:
        rate = RATE
        # Чередование двух «голосов» с разным спектром.
        audio = np.concatenate([
            _tone(3.0, 180), _silence(0.6),
            _tone(3.0, 900), _silence(0.6),
            _tone(3.0, 180), _silence(0.6),
            _tone(3.0, 900),
        ])
        speech = detect_speech(audio, VadConfig())
        assert len(speech.runs) == 4, f"VAD нашёл {len(speech.runs)} участков"

        result = diarize_module.diarize(
            audio, speech, model_dir=Path("/nonexistent"), device="NPU", max_speakers=4,
        )
        assert result.speaker_count == 2, f"ожидалось 2 говорящих, получено {result.speaker_count}"
        assert result.window_count > 5

        # Первый и третий участок — один голос, второй и четвёртый — другой.
        first = majority_speaker(0.0, 3.0, result.segments)
        second = majority_speaker(3.6, 6.6, result.segments)
        third = majority_speaker(7.2, 10.2, result.segments)
        assert first == third, "один и тот же голос получил разные метки"
        assert first != second, "разные голоса склеились в одного говорящего"
    finally:
        diarize_module._compile_model = original


def test_diarization_single_voice_stays_single():
    original = diarize_module._compile_model
    diarize_module._compile_model = lambda path, device, **kwargs: _FakeCompiled()
    try:
        audio = np.concatenate([_tone(3.0, 200), _silence(0.6), _tone(3.0, 200)])
        speech = detect_speech(audio, VadConfig())
        result = diarize_module.diarize(audio, speech, Path("/nonexistent"), "NPU", max_speakers=4)
        assert result.speaker_count == 1
    finally:
        diarize_module._compile_model = original


# ------------------------------------------- нейросетевая сегментация (без модели)

def test_powerset_decoding_maps_classes_to_speakers():
    """Все семь классов: тишина, три одиночных голоса, три пары."""
    logits = np.full((7, 7), -10.0, dtype=np.float32)
    for row in range(7):
        logits[row, row] = 10.0
    active = segment_module.decode_powerset(logits)

    assert not active[0].any(), "класс 0 — тишина"
    assert active[1].tolist() == [True, False, False]
    assert active[2].tolist() == [False, True, False]
    assert active[3].tolist() == [False, False, True]
    assert active[4].tolist() == [True, True, False]
    assert active[5].tolist() == [True, False, True]
    assert active[6].tolist() == [False, True, True]
    assert active[4:].sum(axis=1).tolist() == [2, 2, 2], "классы 4-6 — двое сразу"


def test_powerset_decoding_is_argmax_not_softmax():
    """Масштаб логитов не должен влиять: вероятности нигде не используются."""
    logits = np.array([[0.1, 5.0, 0.2, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert np.array_equal(
        segment_module.decode_powerset(logits),
        segment_module.decode_powerset(logits * 100.0),
    )


def test_frame_time_mapping():
    """Геометрия кадров: от неё зависят все таймкоды реплик."""
    assert segment_module.num_frames(segment_module.WINDOW_SAMPLES) == 589

    times = segment_module.frame_times(589)
    steps = np.diff(times)
    assert np.allclose(steps, segment_module.FRAME_S), "шаг кадров должен быть постоянным"
    assert abs(times[0] - (990 / 2) / RATE) < 1e-9
    # Сдвиг окна сдвигает все кадры ровно на столько же.
    shifted = segment_module.frame_times(589, window_start_s=8.0)
    assert np.allclose(shifted - times, 8.0)


def test_smoothing_fills_short_gaps_and_drops_flicker():
    active = np.zeros((200, 3), dtype=bool)
    active[10:100, 0] = True
    active[50:53, 0] = False        # вдох посреди фразы — заклеить
    active[120:125, 1] = True       # одиночная вспышка — убрать

    smoothed = segment_module.smooth_activity(active, min_gap_s=0.10, min_turn_s=0.20)
    assert smoothed[50:53, 0].all(), "короткий провал внутри реплики не должен её разрывать"
    assert not smoothed[120:125, 1].any(), "вспышка в 5 кадров — не реплика"
    assert smoothed[10:100, 0].all(), "длинная реплика должна уцелеть"


def test_frames_to_turns_boundaries_are_frame_accurate():
    """Смена говорящего внутри окна должна дать границу с точностью до кадра."""
    active = np.zeros((400, 3), dtype=bool)
    active[:200, 0] = True
    active[200:, 1] = True

    turns = segment_module.frames_to_turns(active, 0.0, (0.0, 10.0))
    assert len(turns) == 2
    expected = segment_module.frame_times(400)[200]
    assert abs(turns[0].end - expected) < segment_module.FRAME_S
    assert abs(turns[1].start - expected) < segment_module.FRAME_S
    assert turns[0].local_id != turns[1].local_id


def test_frames_to_turns_excludes_overlap_from_exclusive():
    """Наложение голосов остаётся в границах реплики, но не в `exclusive`."""
    active = np.zeros((300, 3), dtype=bool)
    active[:200, 0] = True
    active[150:250, 1] = True       # 150-200 — говорят оба

    turns = segment_module.frames_to_turns(active, 0.0, (0.0, 10.0))
    first = next(t for t in turns if t.local_id == 0)
    assert first.exclusive_seconds < first.duration, "наложение должно быть исключено"
    assert abs(first.exclusive_seconds - 150 * segment_module.FRAME_S) < 0.05


def test_frames_to_turns_clips_to_trusted_zone():
    """Кадры вне доверенной зоны окна не должны попадать в реплики."""
    active = np.zeros((589, 3), dtype=bool)
    active[:, 0] = True
    turns = segment_module.frames_to_turns(active, 8.0, (9.0, 17.0))
    assert len(turns) == 1
    assert turns[0].start >= 9.0 - 1e-6
    assert turns[0].end <= 17.0 + 1e-6


# --------------------------------------- нейросетевая сегментация (мок модели)

class _FakeSegmentation:
    """
    Подменяет скомпилированную модель сегментации.

    Воспроизводит КОНТРАКТ модели, а не её арифметику: вход (1, 1, 160000)
    float32, выход (1, 589, 7) логитов powerset. Локальный говорящий выводится
    из доминирующей частоты кадра — низкий тон это спикер 1, высокий спикер 2,
    тишина класс 0.

    Подставлять сюда правдоподобные логиты бессмысленно: тест проверяет
    обвязку (нарезку окон, декодирование powerset, отображение кадр->время,
    доверенные зоны, обрезку паддинга), а не обученную сеть.
    """

    def output(self, _index):
        return "logits"

    def __call__(self, inputs):
        audio = np.asarray(inputs[0]).reshape(-1)
        count = segment_module.num_frames(len(audio))
        logits = np.full((1, count, 7), -10.0, dtype=np.float32)
        for frame in range(count):
            center = segment_module.FRAME_OFFSET // 2 + frame * segment_module.FRAME_STEP
            chunk = audio[max(0, center - 256): center + 256]
            if len(chunk) < 64 or float(np.sqrt((chunk ** 2).mean())) < 5e-3:
                logits[0, frame, 0] = 10.0
                continue
            spectrum = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
            freq = np.fft.rfftfreq(len(chunk), 1 / RATE)[int(np.argmax(spectrum[1:])) + 1]
            logits[0, frame, 1 if freq < 500 else 2] = 10.0
        return {"logits": logits}


def test_segmentation_finds_turn_change_inside_one_window():
    """Смена голоса без паузы — то, что энергетический VAD разделить не может."""
    original = segment_module._compile_model
    segment_module._compile_model = lambda path, device: _FakeSegmentation()
    try:
        audio = np.concatenate([_tone(4.0, 180), _tone(5.0, 900)])
        result = segment_module.segment_speakers(audio, Path("/nonexistent"), device="CPU")

        assert len(result.turns) == 2, f"ожидалось 2 реплики, получено {len(result.turns)}"
        assert abs(result.turns[0].end - 4.0) < 0.1, "граница должна быть на 4.0 с"
        assert result.turns[0].local_id != result.turns[1].local_id
    finally:
        segment_module._compile_model = original


def test_segmentation_trims_padding_of_last_window():
    """Хвост дополняется нулями до окна — реплики не должны выходить за запись."""
    original = segment_module._compile_model
    segment_module._compile_model = lambda path, device: _FakeSegmentation()
    try:
        audio = _tone(12.3, 180)
        result = segment_module.segment_speakers(audio, Path("/nonexistent"), device="CPU")
        assert result.turns, "реплики должны быть найдены"
        assert max(t.end for t in result.turns) <= 12.4, "разметка залезла в нулевой паддинг"
    finally:
        segment_module._compile_model = original


def test_dense_segment_last_window_continues_grid_not_end_aligned():
    """
    Регрессия: последнее окно раньше выравнивалось по концу записи (наша
    самодеятельность), а должно продолжать обычную сетку шагов и
    дополняться нулями справа — так делает их `Inference.slide()`
    (unfold + F.pad хвоста, без сдвига старта назад). На AMI это стоило
    0.5 п.п. DER (11.4% -> 10.9%, точное совпадение с PyTorch-эталоном).
    """
    original = dense_module._compile_model
    dense_module._compile_model = lambda path, device: _FakeSegmentation()
    try:
        audio = _tone(13.5, 200)  # 216000 сэмплов: не делится на шаг 1с (16000) без остатка
        result = dense_module.dense_segment(audio, Path("/nonexistent"), device="CPU")
        starts_samples = np.rint(result.starts * RATE).astype(int).tolist()
        assert starts_samples == [0, 16000, 32000, 48000, 64000], (
            f"сетка стартов должна продолжаться регулярным шагом, получено {starts_samples}"
        )
    finally:
        dense_module._compile_model = original


def test_neural_backend_separates_voices_without_silence():
    """
    Сквозной прогон: голоса меняются без пауз, VAD видит один участок речи.

    Замер на этом же входе показывает, ради чего всё делалось. В режиме
    energy окна нарезаются по сплошному участку и те из них, что попали на
    смену голоса, дают смешанный эмбеддинг: получается ТРИ говорящих вместо
    двух (лишний — артефакт смешанных окон), а границы размазаны
    (0.00-5.00, 3.75-8.00, 6.75-8.75, 7.50-11.75). В режиме neural сетка
    окон сбрасывается на границах реплик: два говорящих и границы ровно на
    4.00 и 8.00.
    """
    original_seg = segment_module._compile_model
    original_emb = diarize_module._compile_model
    segment_module._compile_model = lambda path, device: _FakeSegmentation()
    diarize_module._compile_model = lambda path, device, **kwargs: _FakeCompiled()
    try:
        audio = np.concatenate([_tone(4.0, 180), _tone(4.0, 900), _tone(4.0, 180)])
        speech = detect_speech(audio, VadConfig())
        assert len(speech.runs) == 1, "VAD обязан видеть здесь один сплошной участок"

        result = diarize_module.diarize(
            audio, speech, model_dir=Path("/nonexistent"), device="NPU",
            max_speakers=4, backend="neural",
            segmentation_model_dir=Path("/nonexistent"),
        )
        assert result.speaker_count == 2, f"получено {result.speaker_count} говорящих"
        assert result.turn_count >= 3
        assert result.segmentation_device

        first = majority_speaker(0.5, 3.5, result.segments)
        second = majority_speaker(4.5, 7.5, result.segments)
        third = majority_speaker(8.5, 11.5, result.segments)
        assert first == third, "один голос получил разные метки"
        assert first != second, "разные голоса склеились в одного"

        # Границы должны стоять на смене голоса, а не на краю случайного окна.
        changes = [s.start for s in result.segments[1:]]
        assert any(abs(c - 4.0) < 0.15 for c in changes), f"нет границы на 4.0 с: {changes}"
        assert any(abs(c - 8.0) < 0.15 for c in changes), f"нет границы на 8.0 с: {changes}"
    finally:
        segment_module._compile_model = original_seg
        diarize_module._compile_model = original_emb


def test_energy_backend_stays_the_default():
    """Поведение по умолчанию не должно измениться от появления neural."""
    original = diarize_module._compile_model
    diarize_module._compile_model = lambda path, device, **kwargs: _FakeCompiled()
    try:
        audio = np.concatenate([
            _tone(3.0, 180), _silence(0.6), _tone(3.0, 900), _silence(0.6), _tone(3.0, 180),
        ])
        speech = detect_speech(audio, VadConfig())
        result = diarize_module.diarize(
            audio, speech, model_dir=Path("/nonexistent"), device="NPU", max_speakers=4,
        )
        assert result.speaker_count == 2
        assert result.segmentation_device == "", "энергетический режим не трогает сегментацию"
        assert result.turn_count == 0
    finally:
        diarize_module._compile_model = original


# ------------------------------------------------------------------- merge

def test_majority_speaker_by_overlap():
    speakers = [SpeakerSegment(0, 4, "SPEAKER_00"), SpeakerSegment(4, 10, "SPEAKER_01")]
    assert majority_speaker(0, 3, speakers) == "SPEAKER_00"
    assert majority_speaker(5, 9, speakers) == "SPEAKER_01"
    assert majority_speaker(3, 9, speakers) == "SPEAKER_01"


def test_segment_spanning_speaker_change_is_split():
    """Главное улучшение слияния: фраза на стыке реплик не уезжает целиком."""
    asr = [ASRSegment(0.0, 10.0, "один два три четыре пять шесть семь восемь девять десять")]
    speakers = [SpeakerSegment(0.0, 5.0, "SPEAKER_00"), SpeakerSegment(5.0, 10.0, "SPEAKER_01")]

    merged = assign_speakers(asr, speakers)
    assert len(merged) == 2
    assert merged[0].speaker == "SPEAKER_00"
    assert merged[1].speaker == "SPEAKER_01"
    # Текст делится, а не дублируется.
    assert merged[0].text != merged[1].text
    combined = (merged[0].text + " " + merged[1].text).split()
    assert len(combined) == 10


def test_short_foreign_overlap_does_not_split():
    asr = [ASRSegment(0.0, 6.0, "сплошная реплика одного человека без разрезов")]
    speakers = [SpeakerSegment(0.0, 5.7, "SPEAKER_00"), SpeakerSegment(5.7, 6.0, "SPEAKER_01")]
    merged = assign_speakers(asr, speakers)
    assert len(merged) == 1
    assert merged[0].speaker == "SPEAKER_00"


def test_unknown_speaker_when_no_diarization():
    merged = assign_speakers([ASRSegment(0, 2, "текст")], [])
    assert merged[0].speaker == "SPEAKER_UNKNOWN"


def test_speaker_stats():
    segments = assign_speakers(
        [ASRSegment(0, 60, "раз два три четыре пять шесть")],
        [SpeakerSegment(0, 60, "SPEAKER_00")],
    )
    stats = compute_speaker_stats(segments)
    assert stats[0].word_count == 6
    assert abs(stats[0].words_per_minute - 6.0) < 0.01


# ------------------------------------------------------------------ output

def test_exports_and_report_are_written():
    segments = assign_speakers(
        [ASRSegment(0.0, 2.0, "Первая реплика."), ASRSegment(3.0, 5.0, "Вторая реплика.")],
        [SpeakerSegment(0.0, 2.5, "SPEAKER_00"), SpeakerSegment(2.5, 5.0, "SPEAKER_01")],
    )
    stats = compute_speaker_stats(segments)
    meta = {"Файл": "test.wav", "Длительность": "5.0 с"}

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        written = write_all(["json", "txt", "srt", "vtt", "md"], segments, stats, meta, out, "t")
        assert len(written) == 5
        for path in written:
            assert path.stat().st_size > 0

        payload = json.loads((out / "t.json").read_text(encoding="utf-8"))
        assert len(payload["segments"]) == 2
        assert payload["meta"]["Файл"] == "test.wav"

        srt = (out / "t.srt").read_text(encoding="utf-8")
        assert "00:00:00,000 --> 00:00:02,000" in srt
        assert (out / "t.vtt").read_text(encoding="utf-8").startswith("WEBVTT")

        report = out / "t.report.html"
        generate_report(segments, stats, meta, report)
        assert report.stat().st_size > 1000


def test_report_does_not_inject_raw_html():
    """
    Транскрипт — недоверенный текст, он не должен становиться разметкой.

    Защита двухслойная, и проверяются оба слоя:
      1. данные лежат в <script type="application/json">, где парсер HTML
         считает содержимое обычным текстом, а "</" экранируется, чтобы
         "</script>" внутри данных не закрыл тег раньше времени;
      2. в DOM текст попадает через textContent, а не innerHTML.
    Метаданные, наоборот, вставляются в разметку и потому экранируются.
    """
    payload = '<img src=x onerror=alert(1)></script><script>alert(2)</script>'
    segments = assign_speakers([ASRSegment(0, 2, payload)], [SpeakerSegment(0, 2, "SPEAKER_00")])
    stats = compute_speaker_stats(segments)

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "r.html"
        generate_report(segments, stats, {"Файл": "<script>bad()</script>"}, report)
        html = report.read_text(encoding="utf-8")

        body_before_data, _, after = html.partition('<script type="application/json" id="data">')
        data_block, _, rest = after.partition("</script>")
        assert payload not in body_before_data, "полезная нагрузка попала в разметку до данных"
        assert payload not in rest, "полезная нагрузка попала в разметку после данных"
        assert "<\\/script>" in data_block, "последовательность </ не экранирована в данных"

        # Метаданные экранируются, так как вставляются прямо в разметку.
        assert "<script>bad()</script>" not in html
        assert "&lt;script&gt;bad()&lt;/script&gt;" in html

        # Рендер идёт через textContent — innerHTML для данных не используется.
        assert ".innerHTML = r.text" not in html
        assert "textContent = r.text" in html


# ------------------------------------------------------------------- DER

def test_der_perfect_match_is_zero():
    reference = [(0.0, 5.0, "A"), (5.0, 10.0, "B")]
    hypothesis = [SpeakerSegment(0.0, 5.0, "SPEAKER_00"), SpeakerSegment(5.0, 10.0, "SPEAKER_01")]
    result = compute_der(reference, hypothesis, collar_s=0.0)
    assert result.der < 0.01
    assert result.mapping == {"SPEAKER_00": "A", "SPEAKER_01": "B"}


def test_der_counts_missed_and_false_alarm_separately():
    reference = [(0.0, 10.0, "A")]
    # Гипотеза видит только половину речи и добавляет 2с ложной тревоги после.
    hypothesis = [SpeakerSegment(0.0, 5.0, "SPEAKER_00"), SpeakerSegment(11.0, 13.0, "SPEAKER_00")]
    result = compute_der(reference, hypothesis, collar_s=0.0)
    assert abs(result.miss_s - 5.0) < 0.05, f"пропущено должно быть 5с, получено {result.miss_s}"
    assert abs(result.false_alarm_s - 2.0) < 0.05, f"ложная тревога должна быть 2с, получено {result.false_alarm_s}"
    assert result.confusion_s < 0.05


def test_der_permutation_search_finds_correct_speaker_mapping():
    """Метки гипотезы специально перепутаны местами относительно эталона."""
    reference = [(0.0, 5.0, "A"), (5.0, 10.0, "B"), (10.0, 15.0, "A")]
    hypothesis = [
        SpeakerSegment(0.0, 5.0, "SPEAKER_01"),   # на самом деле A, но метка 01
        SpeakerSegment(5.0, 10.0, "SPEAKER_00"),  # на самом деле B, но метка 00
        SpeakerSegment(10.0, 15.0, "SPEAKER_01"),
    ]
    result = compute_der(reference, hypothesis, collar_s=0.0)
    assert result.der < 0.01, "перебор перестановок должен найти верное сопоставление меток"
    assert result.mapping == {"SPEAKER_01": "A", "SPEAKER_00": "B"}


def test_der_collar_ignores_boundary_jitter():
    reference = [(0.0, 5.0, "A"), (5.0, 10.0, "B")]
    # Граница гипотезы сдвинута на 0.1с относительно истинной.
    hypothesis = [SpeakerSegment(0.0, 5.1, "SPEAKER_00"), SpeakerSegment(5.1, 10.0, "SPEAKER_01")]
    with_collar = compute_der(reference, hypothesis, collar_s=0.25)
    without_collar = compute_der(reference, hypothesis, collar_s=0.0)
    assert with_collar.der < 0.01, "0.1с дрожание границы не должно штрафоваться при collar=0.25"
    assert without_collar.der > 0.0, "без collar дрожание границы обязано быть видно"


def test_der_skip_overlap_excludes_overlapping_frames():
    # 4-6с говорят одновременно A и B; гипотеза (без наложения) слышит только A.
    reference = [(0.0, 6.0, "A"), (4.0, 8.0, "B")]
    hypothesis = [SpeakerSegment(0.0, 8.0, "SPEAKER_00")]
    with_overlap = compute_der(reference, hypothesis, collar_s=0.0, skip_overlap=False)
    without_overlap = compute_der(reference, hypothesis, collar_s=0.0, skip_overlap=True)
    assert with_overlap.miss_s > 1.0, "наложенный участок должен дать пропуски без skip_overlap"
    assert without_overlap.miss_s < 0.05, "skip_overlap должен исключить наложенный участок из подсчёта"


def test_der_credits_correct_overlap_hypothesis():
    """
    Регрессия на найденный баг: гипотеза корректно называет ОБОИХ
    одновременных говорящих (архитектурно диаризация на это способна —
    см. _segments_from_turns в diarize_npu.py), и DER обязан это засчитать
    как правильное разделение, а не как ошибку.
    """
    reference = [(0.0, 3.0, "A"), (0.0, 3.0, "B")]
    hypothesis = [
        SpeakerSegment(0.0, 3.0, "SPEAKER_00"),
        SpeakerSegment(0.0, 3.0, "SPEAKER_01"),
    ]
    result = compute_der(reference, hypothesis, collar_s=0.0)
    assert result.der < 0.01, f"оба говорящих названы верно, DER должен быть ~0, получено {result.der:.2%}"
    assert result.miss_s < 0.05
    assert result.confusion_s < 0.05


def test_der_partial_overlap_credit():
    """
    Типичный для нашей системы случай: гипотеза называет только ОДНОГО из
    двух одновременных говорящих (второй пропущен, а не перепутан).
    """
    reference = [(0.0, 3.0, "A"), (0.0, 3.0, "B")]
    hypothesis = [SpeakerSegment(0.0, 3.0, "SPEAKER_00")]  # соответствует A
    result = compute_der(reference, hypothesis, collar_s=0.0)
    assert abs(result.miss_s - 3.0) < 0.05, "второй говорящий должен уйти в miss, не в confusion"
    assert result.confusion_s < 0.05, "названный говорящий назван верно — не confusion"


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  OK    {name}")
        except AssertionError as e:
            failed += 1
            print(f"  ПРОВАЛ {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ОШИБКА {name}: {type(e).__name__}: {e}")
    print(f"\nВсего: {len(tests)}, провалов: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

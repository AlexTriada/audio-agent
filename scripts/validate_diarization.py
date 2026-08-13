#!/usr/bin/env python3
"""
Проверка диаризации на реальной записи — без ручной разметки.

Отвечает на вопрос, который нельзя закрыть модульными тестами: действительно
ли эмбеддинги отделяют говорящих на ВАШЕМ звуке, микрофоне и акустике.

Идея проверки: основной тон голоса (F0) измеряется автокорреляцией — это
полностью независимый от нейросети признак. Если кластеры, полученные по
эмбеддингам, различаются ещё и по F0, значит разделение опирается на голос,
а не на шум. Если кластеры имеют одинаковый F0 — разделение фиктивное.

F0 не является эталоном: два человека могут иметь близкий тон, а один
человек — менять высоту голоса. Поэтому вывод скрипта — это свидетельство,
а не оценка точности.

    python scripts/validate_diarization.py --audio запись.wav
    python scripts/validate_diarization.py --audio запись.wav --backend openvino
    python scripts/validate_diarization.py --audio запись.wav --windows neural --dump-turns

По умолчанию используется onnxruntime на CPU: проверяется корректность
препроцессинга и кластеризации, а они от устройства не зависят.

`--windows neural` берёт границы окон не из энергетического VAD, а из
нейросетевой сегментации (`src/segment_npu.py`) — так виден эффект того же
переключения, что и в `main.py --diarize-backend`, без полного прогона
Whisper. `--dump-turns` печатает найденные сетью реплики до кластеризации —
самый быстрый способ проверить глазами, нашлась ли граница на смене
говорящего, ещё до того, как считать эмбеддинги.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio_prep import prepare_audio, read_wav_mono16k  # noqa: E402
from src.cluster import cluster_speakers  # noqa: E402
from src.diarize_npu import MODEL_FILENAME, WINDOW_FRAMES, _embedding_windows  # noqa: E402
from src.fbank import apply_cmn, compute_fbank  # noqa: E402
from src.segment_npu import SegmentationError, segment_speakers  # noqa: E402
from src.vad import VadConfig, detect_speech  # noqa: E402

RATE = 16000


def window_f0(chunk: np.ndarray, low: int = 60, high: int = 350) -> float:
    """Медианный основной тон окна по автокорреляции; nan если не определён."""
    values = []
    size = int(0.05 * RATE)
    for start in range(0, len(chunk) - size, int(0.025 * RATE)):
        frame = chunk[start:start + size].astype(np.float64)
        if np.sqrt((frame ** 2).mean()) < 0.015:
            continue
        frame = frame - frame.mean()
        auto = np.correlate(frame, frame, "full")[len(frame) - 1:]
        if auto[0] <= 0:
            continue
        auto /= auto[0]
        lo, hi = RATE // high, RATE // low
        window = auto[lo:hi]
        if len(window) == 0:
            continue
        peak = int(np.argmax(window))
        if window[peak] > 0.35:
            values.append(RATE / (lo + peak))
    return float(np.median(values)) if len(values) >= 3 else float("nan")


def make_embedder(model_path: Path, backend: str, device: str):
    """Возвращает функцию признаки -> эмбеддинг для выбранного бэкенда."""
    if backend == "openvino":
        import openvino as ov
        core = ov.Core()
        model = core.read_model(model_path)
        model.reshape({model.inputs[0].any_name: [1, WINDOW_FRAMES, 80]})
        compiled = core.compile_model(model, device)
        output = compiled.output(0)
        return lambda feats: compiled([feats])[output].reshape(-1)

    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    return lambda feats: session.run([out_name], {name: feats})[0].reshape(-1)


def embed_window(chunk: np.ndarray, embedder, use_cmn: bool) -> np.ndarray | None:
    features = compute_fbank(chunk)
    valid = min(len(features), WINDOW_FRAMES)
    if valid < 40:
        return None
    if use_cmn:
        features = apply_cmn(features, valid_frames=valid)
    tensor = np.zeros((1, WINDOW_FRAMES, 80), dtype=np.float32)
    tensor[0, :valid] = features[:valid]
    vector = embedder(tensor)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-9 else None


def collect(
    audio: np.ndarray, embedder, use_cmn: bool,
    intervals: list[tuple[float, float]], min_span: float = 0.75,
):
    """
    Считает эмбеддинги по заданным интервалам.

    `intervals` — либо речевые участки VAD, либо реплики нейросетевой
    сегментации (см. `main`): сам выбор источника — это и есть переключение
    `--windows vad|neural`, здесь код от него не зависит.
    """
    vectors, pitches, starts = [], [], []
    for start, end in _embedding_windows(intervals, min_span):
        chunk = audio[int(start * RATE): int(end * RATE)]
        if len(chunk) < int(min_span * RATE):
            continue
        vector = embed_window(chunk, embedder, use_cmn)
        if vector is None:
            continue
        vectors.append(vector)
        pitches.append(window_f0(chunk))
        starts.append(start)
    return np.asarray(vectors), np.asarray(pitches), np.asarray(starts)


def separability(vectors: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    same, diff = [], []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            similarity = float(vectors[i] @ vectors[j])
            (same if labels[i] == labels[j] else diff).append(similarity)
    return (
        float(np.mean(same)) if same else float("nan"),
        float(np.mean(diff)) if diff else float("nan"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", required=True, help="аудиофайл любого формата (через ffmpeg)")
    parser.add_argument("--model-dir", default="./models/wespeaker")
    parser.add_argument("--backend", choices=["onnxruntime", "openvino"], default="onnxruntime")
    parser.add_argument("--device", default="NPU", help="только для --backend openvino")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--cluster-method", choices=["agglomerative", "hdbscan"], default="agglomerative")
    parser.add_argument("--use-umap", action="store_true")
    parser.add_argument("--windows", choices=["vad", "neural"], default="vad",
                        help="источник границ окон: vad — энергетический (по умолчанию, как раньше), "
                             "neural — нейросетевая сегментация pyannote")
    parser.add_argument("--segmentation-model-dir", default="./models/pyannote-segmentation")
    parser.add_argument("--segmentation-device", default="NPU",
                        help="только для --windows neural")
    parser.add_argument("--dump-turns", action="store_true",
                        help="напечатать реплики нейросегментации до кластеризации и выйти "
                             "(требует --windows neural)")
    parser.add_argument("--check-cmn", action="store_true",
                        help="дополнительно посчитать эмбеддинги без CMN для сравнения "
                             "(вдвое дольше — считает всё заново)")
    args = parser.parse_args()

    if args.dump_turns and args.windows != "neural":
        print("--dump-turns требует --windows neural", file=sys.stderr)
        return 1

    source = Path(args.audio)
    if source.suffix.lower() == ".wav":
        audio, rate = read_wav_mono16k(source)
        if rate != RATE:
            audio = prepare_audio(source, Path("./output/_validate")).samples
    else:
        audio = prepare_audio(source, Path("./output/_validate")).samples

    print(f"Файл: {source.name}; длительность {len(audio) / RATE:.1f} с")

    # --dump-turns смотрит только на границы сети — модель говорящих (WeSpeaker)
    # для этого не нужна вовсе, поэтому она не загружается раньше времени.
    if args.windows == "neural":
        try:
            segmentation = segment_speakers(
                audio, Path(args.segmentation_model_dir), device=args.segmentation_device,
            )
        except SegmentationError as error:
            print(f"Не удалось выполнить сегментацию: {error}", file=sys.stderr)
            return 1
        print(f"Сегментация ({segmentation.device}): реплик {len(segmentation.turns)}, "
              f"речь {segmentation.speech_seconds:.1f} с, наложение {segmentation.overlap_seconds:.1f} с")
        if args.dump_turns:
            for turn in segmentation.turns:
                print(f"  {turn.start:7.2f}-{turn.end:7.2f}  local_id={turn.local_id}  "
                      f"exclusive={turn.exclusive_seconds:.2f}с")
            return 0
        intervals = [span for turn in segmentation.turns for span in (turn.exclusive or [(turn.start, turn.end)])]
        min_span = 0.45
    else:
        speech = detect_speech(audio, VadConfig())
        intervals = list(speech.runs)
        min_span = 0.75

    model_path = Path(args.model_dir) / MODEL_FILENAME
    if not model_path.is_file():
        print(f"Модель не найдена: {model_path}\n"
              "Скачайте: python export_model.py --speaker-model", file=sys.stderr)
        return 1
    try:
        embedder = make_embedder(model_path, args.backend, args.device)
    except Exception as error:  # noqa: BLE001
        print(f"Не удалось загрузить модель через {args.backend}: {error}", file=sys.stderr)
        return 1

    print(f"Бэкенд эмбеддингов: {args.backend}" + (f" ({args.device})" if args.backend == "openvino" else ""))

    vectors, pitches, starts = collect(audio, embedder, use_cmn=True, intervals=intervals, min_span=min_span)
    print(f"Окон эмбеддинга: {len(vectors)}\n")

    if len(vectors) < 2:
        print("Слишком мало речи для проверки.")
        return 1

    labels, confidence = cluster_speakers(
        vectors, max_speakers=6, num_speakers=args.num_speakers, threshold=args.threshold,
        method=args.cluster_method, use_umap=args.use_umap,
    )
    same, diff = separability(vectors, labels)

    print("=" * 70)
    print("РЕЗУЛЬТАТ РАЗДЕЛЕНИЯ")
    print("=" * 70)
    print(f"Говорящих найдено: {len(set(labels))}; уверенность (силуэт): {confidence:.2f}")
    print(f"Близость внутри кластера {same:.3f}, между кластерами {diff:.3f}, "
          f"зазор {same - diff:+.3f}\n")

    valid = ~np.isnan(pitches)
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        both = mask & valid
        pitch = (f"{np.median(pitches[both]):5.1f} Гц "
                 f"[{np.percentile(pitches[both], 25):.0f}-{np.percentile(pitches[both], 75):.0f}]"
                 if both.sum() else "не определён")
        times = ", ".join(f"{t:.0f}с" for t in starts[mask][:6])
        print(f"  SPEAKER_{cluster:02d}: окон {mask.sum():3d}  основной тон {pitch}")
        print(f"              реплики с: {times}")

    print()
    print("=" * 70)
    print("НЕЗАВИСИМАЯ ПРОВЕРКА ПО ОСНОВНОМУ ТОНУ")
    print("=" * 70)
    groups = [np.median(pitches[(labels == c) & valid])
              for c in sorted(set(labels)) if ((labels == c) & valid).sum()]
    if len(groups) < 2:
        print("Один говорящий — сравнивать не с чем.")
        print("Это ожидаемо для монолога; для диалога проверьте запись и порог.")
    else:
        spread = max(groups) - min(groups)
        print(f"Разница медианного тона между кластерами: {spread:.1f} Гц")
        if spread >= 20:
            print("ВЫВОД: кластеры различаются и по независимому признаку — "
                  "разделение опирается на голос.")
        elif spread >= 8:
            print("ВЫВОД: различие слабое. Возможно, голоса действительно похожи. "
                  "Если участников больше, укажите --num-speakers N.")
        else:
            print("ВЫВОД: тон у кластеров практически одинаковый. Разделение, "
                  "скорее всего, фиктивное — поднимите --threshold или задайте "
                  "--num-speakers.")

    if args.check_cmn:
        print()
        print("Влияние CMN (должна заметно увеличивать зазор):")
        for use_cmn in (True, False):
            vecs, _, _ = collect(audio, embedder, use_cmn=use_cmn, intervals=intervals, min_span=min_span)
            if len(vecs) < 2:
                continue
            lab, _ = cluster_speakers(vecs, max_speakers=6, threshold=args.threshold)
            s, d = separability(vecs, lab)
            gap = s - d if not np.isnan(d) else float("nan")
            print(f"  CMN={'вкл ' if use_cmn else 'выкл'}: кластеров {len(set(lab))}, зазор {gap:+.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Агент локальной расшифровки аудио с исполнением на Intel NPU.

  python main.py запись.mp3
  python main.py запись.mp3 --quality normal --num-speakers 3
  python main.py --check                 # что видит OpenVINO
  python main.py --self-test             # проверка пайплайна без моделей

Пайплайн: ffmpeg -> VAD -> Whisper (NPU) -> pyannote segmentation (NPU) ->
WeSpeaker ECAPA (NPU) -> слияние по границам реплик ->
JSON/TXT/SRT/VTT/MD + HTML-отчёт.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

from src.asr_npu import ASRError, transcribe
from src.audio_prep import AudioPrepError, prepare_audio
from src.devices import DeviceError, available_devices, choose_device
from src.diarize_npu import DiarizationError, SpeakerSegment
from src.diarize_npu import diarize as diarize_npu
from src.export_formats import write_all
from src.infographic import generate_report
from src.merge import assign_speakers, compute_speaker_stats
from src.vad import VadConfig, detect_speech


def step(message: str) -> None:
    print(message, flush=True)


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_check() -> int:
    try:
        devices = available_devices()
    except DeviceError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    print("Устройства OpenVINO:", ", ".join(devices) if devices else "—")
    print("NPU доступен." if any(d.upper().startswith("NPU") for d in devices)
          else "NPU не обнаружен — см. README, раздел «Проверка NPU».")
    return 0


def cmd_self_test(cfg: dict) -> int:
    """
    Прогон всего пайплайна кроме нейросетей на синтетическом аудио.

    Проверяет VAD, слияние, экспорт и отчёт без скачивания моделей и без NPU,
    поэтому годится как быстрая проверка после установки.
    """
    import numpy as np

    from src.asr_npu import ASRSegment

    rate = 16000
    duration = 12
    t = np.arange(rate * duration) / rate
    audio = np.zeros_like(t, dtype=np.float32)
    # Два «тембра» с паузами между репликами.
    for start, end, freq in [(0.5, 3.0, 180.0), (4.0, 6.5, 320.0), (8.0, 11.0, 180.0)]:
        mask = (t >= start) & (t < end)
        audio[mask] = 0.25 * np.sin(2 * np.pi * freq * t[mask]).astype(np.float32)

    speech = detect_speech(audio, VadConfig(**cfg["vad"]))
    step(f"VAD: найдено речевых участков — {len(speech.runs)}, речь {speech.speech_seconds:.1f} с "
         f"из {speech.total_seconds:.1f} с, шум {speech.noise_dbfs:.1f} dBFS")
    if len(speech.runs) != 3:
        print(f"Самотест не пройден: ожидалось 3 участка, получено {len(speech.runs)}", file=sys.stderr)
        return 1

    asr = [
        ASRSegment(0.5, 3.0, "Первая реплика для проверки пайплайна."),
        ASRSegment(4.0, 6.5, "Ответ второго говорящего."),
        ASRSegment(8.0, 11.0, "Заключительная реплика первого."),
    ]
    speakers = [
        SpeakerSegment(0.5, 3.0, "SPEAKER_00"),
        SpeakerSegment(4.0, 6.5, "SPEAKER_01"),
        SpeakerSegment(8.0, 11.0, "SPEAKER_00"),
    ]

    transcript = assign_speakers(asr, speakers)
    stats = compute_speaker_stats(transcript)
    out_dir = Path(cfg["output"]["dir"]) / "self-test"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {"Файл": "self-test (синтетика)", "Длительность": f"{duration} с",
            "Устройство ASR": "не использовалось", "Устройство диаризации": "не использовалось"}
    written = write_all(cfg["output"]["formats"], transcript, stats, meta, out_dir, "self-test")
    generate_report(transcript, stats, meta, out_dir / "self-test.report.html")

    step(f"Самотест пройден. Файлов создано: {len(written) + 1} в {out_dir.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_audio", nargs="?", help="аудио/видео файл любого формата, понятного ffmpeg")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quality", choices=["fast", "normal"])
    parser.add_argument("--language")
    parser.add_argument("--hotwords", help="имена/термины через запятую — подсказка Whisper на редких словах")
    parser.add_argument("--num-speakers", type=int, help="точное число говорящих, если известно")
    parser.add_argument("--no-diarize", action="store_true", help="только транскрипт, без разделения по говорящим")
    parser.add_argument("--diarize-backend", choices=["energy", "neural"],
                        help="как искать границы реплик: neural — обученной сетью (по умолчанию), "
                             "energy — по энергетическому VAD")
    parser.add_argument("--cluster-method", choices=["agglomerative", "hdbscan"],
                        help="как кластеризовать говорящих (по умолчанию — agglomerative)")
    parser.add_argument("--embedding-model", choices=["ecapa", "community1"],
                        help="модель эмбеддингов говорящих (по умолчанию — ecapa); community1 — "
                             "честный перенос pyannote/speaker-diarization-community-1, точнее "
                             "(DER 10.9%% против 12.6%% на AMI), но требует torch+pyannote.audio "
                             "и huggingface-cli login — см. README")
    parser.add_argument("--use-umap", action="store_true",
                        help="снизить размерность перед hdbscan (только с --cluster-method hdbscan); "
                             "~15-25с на каждый запуск, полезно на многочасовых записях")
    parser.add_argument("--cohort", help="путь к когорте для AS-Norm (см. scripts/build_cohort.py)")
    parser.add_argument("--allow-fallback", action="store_true", help="разрешить GPU/CPU, если NPU недоступен")
    parser.add_argument("--output", help="папка результата (по умолчанию из config.yaml)")
    parser.add_argument("--check", action="store_true", help="показать устройства OpenVINO и выйти")
    parser.add_argument("--self-test", action="store_true", help="проверить пайплайн на синтетике без моделей")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.check:
        return cmd_check()

    cfg = load_config(args.config)
    if args.self_test:
        return cmd_self_test(cfg)

    if not args.input_audio:
        build_parser().print_help()
        return 2

    input_path = Path(args.input_audio)
    quality = args.quality or cfg["asr"]["quality"]
    model_entry = cfg["asr"]["models"][quality]
    language = args.language or cfg["asr"]["language"]
    hotwords = args.hotwords or cfg["asr"].get("hotwords")
    diarize_on = cfg["diarization"]["enabled"] and not args.no_diarize
    diarize_backend = args.diarize_backend or cfg["diarization"]["backend"]
    segmentation_cfg = cfg["diarization"].get("segmentation", {})
    cluster_method = args.cluster_method or cfg["diarization"].get("cluster_method", "agglomerative")
    embedding_model = args.embedding_model or cfg["diarization"].get("embedding_model", "ecapa")
    use_umap = args.use_umap or cfg["diarization"].get("use_umap", False)
    cohort_setting = args.cohort or cfg["diarization"].get("cohort_path")
    cohort_path = Path(cohort_setting) if cohort_setting else None
    as_norm_threshold = cfg["diarization"].get("as_norm_threshold")
    allow_fallback = args.allow_fallback or cfg["device"]["allow_fallback"]

    out_dir = Path(args.output or cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = input_path.stem

    # 0. Устройство — до тяжёлой работы, чтобы не тратить время впустую.
    # У конкретной модели может быть переопределение устройства в config.yaml
    # (например, medium молча ломается на NPU — см. models.high.device):
    # обычный --allow-fallback тут не поможет, потому что NPU не выдаёт
    # ошибку, а значит откат по diagnostics не сработает.
    preferred_device = model_entry.get("device", cfg["device"]["preferred"])
    try:
        device = choose_device(preferred_device, allow_fallback, cfg["device"]["fallback_order"])
    except DeviceError as e:
        print(f"\nУстройство недоступно.\n{e}", file=sys.stderr)
        return 1
    step(f"[0/5] Устройство: {device.selected} (видно OpenVINO: {', '.join(device.available)})")
    if device.fallback_reason:
        step(f"      ВНИМАНИЕ: {device.fallback_reason}")

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Аудио
        step("[1/5] Подготовка аудио (ffmpeg → 16 кГц моно)...")
        try:
            audio = prepare_audio(input_path, tmp)
        except AudioPrepError as e:
            print(f"Ошибка подготовки аудио: {e}", file=sys.stderr)
            return 1
        step(f"      Длительность: {audio.duration_s:.1f} с")

        # 2. VAD
        step("[2/5] Поиск речи (энергетический VAD)...")
        speech = detect_speech(audio.samples, VadConfig(**cfg["vad"]))
        step(f"      Речь: {speech.speech_seconds:.1f} с ({speech.speech_ratio * 100:.0f}%), "
             f"участков {len(speech.runs)}, фон {speech.noise_dbfs:.1f} dBFS")
        if not speech.runs:
            print("В файле не обнаружено речи. Проверьте запись или ослабьте vad.min_snr_db.", file=sys.stderr)
            return 1

        # 3. ASR
        step(f"[3/5] Распознавание речи на {device.selected} (Whisper {quality})...")
        try:
            asr = transcribe(
                audio.samples, speech, model_entry["dir"], device.selected,
                language=language, max_new_tokens=cfg["asr"]["max_new_tokens"],
                hotwords=hotwords,
            )
        except ASRError as e:
            print(f"\nОшибка ASR: {e}", file=sys.stderr)
            return 1
        step(f"      Сегментов: {len(asr.segments)}; отфильтровано: {len(asr.dropped)}; "
             f"RTF: {asr.real_time_factor:.2f} ({asr.elapsed_s:.1f} с)")

        # 4. Диаризация
        speakers: list[SpeakerSegment] = []
        diar_device, diar_note = "не использовалось", "диаризация отключена"
        diar_confidence: float | None = None
        if diarize_on:
            # Своё устройство, не обязательно то же, что у ASR: у Whisper-medium
            # (quality: normal) устройство GPU (NPU молча возвращает пустой
            # текст), но диаризация на NPU даёт лучший DER — сдвигать её вслед
            # за ASR не нужно (см. diarization.device в config.yaml).
            diar_device_setting = cfg["diarization"].get("device") or device.selected
            if embedding_model == "community1":
                method = "pyannote community-1 (плотная сегментация + WeSpeakerResNet34 + VBx)"
                diar_model_dir = Path(cfg["diarization"].get("community1_model_dir", "./models/community1"))
            else:
                method = ("pyannote segmentation + WeSpeaker ECAPA" if diarize_backend == "neural"
                          else "энергетический VAD + WeSpeaker ECAPA")
                diar_model_dir = Path(cfg["diarization"]["model_dir"])
            step(f"[4/5] Разделение говорящих на {diar_device_setting} ({method})...")
            try:
                result = diarize_npu(
                    audio.samples, speech, diar_model_dir,
                    device=diar_device_setting,
                    num_speakers=args.num_speakers or cfg["diarization"]["num_speakers"],
                    max_speakers=cfg["diarization"]["max_speakers"],
                    threshold=cfg["diarization"]["threshold"],
                    backend=diarize_backend,
                    segmentation_model_dir=Path(segmentation_cfg.get(
                        "model_dir", "./models/pyannote-segmentation")),
                    segmentation_device=segmentation_cfg.get("device") or None,
                    min_gap_s=segmentation_cfg.get("min_gap_s", 0.10),
                    min_turn_s=segmentation_cfg.get("min_turn_s", 0.20),
                    cluster_method=cluster_method,
                    use_umap=use_umap,
                    cohort_path=cohort_path,
                    as_norm_threshold=as_norm_threshold,
                    embedding_model=embedding_model,
                )
                speakers, diar_device, diar_note = result.segments, result.device, result.note
                diar_confidence = result.confidence
                if diarize_backend == "neural" or embedding_model == "community1":
                    step(f"      Реплик найдено: {result.turn_count} (сегментация на "
                         f"{result.segmentation_device}); наложение речи: "
                         f"{result.overlap_seconds:.1f} с")
                if embedding_model == "community1":
                    step(f"      Говорящих: {result.speaker_count}; окон эмбеддинга: {result.window_count}")
                else:
                    step(f"      Говорящих: {result.speaker_count}; окон эмбеддинга: {result.window_count}; "
                         f"уверенность разделения: {result.confidence:.2f}")
                    if result.speaker_count > 1 and result.confidence < 0.25:
                        step("      ВНИМАНИЕ: голоса разделены неуверенно. Если число "
                             "говорящих известно, укажите --num-speakers N.")
            except DiarizationError as e:
                print(f"\nОшибка диаризации: {e}", file=sys.stderr)
                return 1
        else:
            step("[4/5] Диаризация отключена (--no-diarize).")

        # 5. Слияние и вывод
        step("[5/5] Слияние и отчёты...")
        transcript = assign_speakers(asr.segments, speakers)
        stats = compute_speaker_stats(transcript)

        audio_href = None
        if cfg["output"]["make_report"] and cfg["output"]["copy_audio"]:
            copied = out_dir / f"{base_name}.16k.wav"
            shutil.copyfile(audio.path, copied)
            audio_href = copied.name

        meta = {
            "Файл": input_path.name,
            "Длительность": f"{audio.duration_s:.1f} с",
            "Речь по VAD": f"{speech.speech_seconds:.1f} с ({speech.speech_ratio * 100:.0f}%)",
            "Модель ASR": f"{model_entry['source']} ({quality})",
            "Устройство ASR": asr.device,
            "Скорость ASR (RTF)": f"{asr.real_time_factor:.2f}",
            "Устройство диаризации": diar_device,
            "Метод диаризации": diar_note,
            "Говорящих": str(len(stats)),
            "Отфильтровано сегментов": str(len(asr.dropped)),
        }
        # community1 не считает силуэт (confidence всегда 0.0 — не сигнал,
        # не показываем, чтобы не выглядело как «неуверенное» разделение).
        if diar_confidence is not None and embedding_model != "community1":
            meta["Уверенность разделения"] = f"{diar_confidence:.2f}"
        if diarize_on and diarize_backend == "neural" and embedding_model != "community1" and speakers:
            # Сегментация может считаться не на том же устройстве, что
            # эмбеддинги, — это должно быть видно в отчёте.
            meta["Устройство сегментации"] = result.segmentation_device
            meta["Реплик найдено"] = str(result.turn_count)
            meta["Наложение речи"] = f"{result.overlap_seconds:.1f} с"
        elif diarize_on and embedding_model == "community1" and speakers:
            meta["Устройство сегментации"] = result.segmentation_device
        if device.fallback_reason:
            meta["Откат устройства"] = device.fallback_reason

        written = write_all(cfg["output"]["formats"], transcript, stats, meta, out_dir, base_name)
        if cfg["output"]["make_report"]:
            warning = device.fallback_reason if device.fallback_reason else None
            generate_report(transcript, stats, meta, out_dir / f"{base_name}.report.html",
                            audio_href=audio_href, warning=warning)
            written.append(out_dir / f"{base_name}.report.html")

    print(f"\nГотово. Файлов: {len(written)}. Папка: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

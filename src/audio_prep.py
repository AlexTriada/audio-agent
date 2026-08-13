"""
Приведение входного файла к 16 кГц моно и загрузка в память.

ffmpeg вызывается напрямую через subprocess: он всё равно нужен как
системная зависимость для чтения mp3/m4a/mp4, а обёртки поверх него
добавляют пакет ради конкатенации аргументов. WAV читается через модуль
wave из стандартной библиотеки, поэтому soundfile/librosa не требуются.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGET_RATE = 16000


class AudioPrepError(RuntimeError):
    pass


@dataclass
class PreparedAudio:
    path: Path
    samples: np.ndarray  # float32, моно, [-1, 1]
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise AudioPrepError(
            "ffmpeg не найден в PATH. Установите его и перезапустите терминал:\n"
            "  winget install Gyan.FFmpeg"
        )


def convert_to_wav(input_path: Path, out_path: Path, sample_rate: int = TARGET_RATE) -> Path:
    _require_ffmpeg()
    if not input_path.exists():
        raise AudioPrepError(f"Входной файл не найден: {input_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(input_path),
            "-ac", "1", "-ar", str(sample_rate), "-sample_fmt", "s16",
            "-vn", str(out_path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise AudioPrepError(
            f"ffmpeg не смог обработать {input_path.name}:\n{result.stderr[-1500:]}"
        )
    return out_path


def read_wav_mono16k(path: Path) -> tuple[np.ndarray, int]:
    """Читает 16-битный моно WAV в float32 [-1, 1] средствами стандартной библиотеки."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())

    if width != 2:
        raise AudioPrepError(f"Ожидался 16-битный WAV, получено {width * 8} бит.")

    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def prepare_audio(input_path: str | Path, work_dir: str | Path, sample_rate: int = TARGET_RATE) -> PreparedAudio:
    """Конвертирует файл любого поддерживаемого ffmpeg формата и загружает его."""
    input_path = Path(input_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    wav_path = work_dir / f"{input_path.stem}.16k.wav"
    convert_to_wav(input_path, wav_path, sample_rate)
    samples, rate = read_wav_mono16k(wav_path)

    if rate != sample_rate:
        raise AudioPrepError(f"Ожидалось {sample_rate} Гц после конвертации, получено {rate} Гц.")
    if len(samples) == 0:
        raise AudioPrepError(f"В файле {input_path.name} не найдено аудиоданных.")

    return PreparedAudio(path=wav_path, samples=samples, sample_rate=rate)

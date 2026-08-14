"""
Kaldi-совместимые fbank-признаки (80 mel) на чистом numpy.

Зачем свой fbank, а не torchaudio.compliance.kaldi.fbank: единственное, ради
чего в проекте иначе пришлось бы тянуть torch + torchaudio (~2.5 ГБ колёс и
несколько минут установки) — это вычисление мел-фильтрбанка, то есть обычное
БПФ с треугольными фильтрами. Нейросеть (WeSpeaker ECAPA) исполняется через
OpenVINO на NPU и torch не требует вовсе. Поэтому препроцессинг реализован
на numpy: установка проекта становится радикально легче, а поведение —
воспроизводимым.

Реализация повторяет kaldi (и, соответственно, torchaudio.compliance.kaldi)
с параметрами, которые использует WeSpeaker:
    sample_frequency=16000, num_mel_bins=80, frame_length=25 мс,
    frame_shift=10 мс, dither=0, snip_edges=True, preemphasis=0.97,
    remove_dc_offset=True, окно Povey, low_freq=20, high_freq=Nyquist.

ВАЖНО: WeSpeaker по умолчанию применяет CMN (вычитание среднего по времени)
перед подачей в сеть — параметр `cmn=True` в его extract_embedding. Без CMN
эмбеддинги заметно деградируют, и говорящие начинают «слипаться» в один
кластер. Здесь CMN реализован в apply_cmn() и считается ТОЛЬКО по валидным
(непадденным) кадрам — иначе нули паддинга смещают среднее.

Честное ограничение: численное совпадение с torchaudio в этой среде
проверить не удалось (torch не устанавливается — сеть закрыта). Для сверки
на вашей машине, где torch уже стоит, есть scripts/verify_fbank.py: он
сравнивает этот numpy-код с torchaudio и печатает максимальное расхождение.
Запустите его один раз перед боевым использованием диаризации.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
NUM_MEL_BINS = 80
PREEMPHASIS = 0.97
LOW_FREQ = 20.0
EPSILON = np.finfo(np.float32).eps


def _mel_scale(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _povey_window(size: int) -> np.ndarray:
    # kaldi: povey = hann ** 0.85, где hann = 0.5 - 0.5*cos(2*pi*n/(N-1))
    n = np.arange(size, dtype=np.float64)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (size - 1))
    return np.power(hann, 0.85)


def _hamming_window(size: int) -> np.ndarray:
    # kaldi: hamming = 0.54 - 0.46*cos(2*pi*n/(N-1))
    n = np.arange(size, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (size - 1))


_WINDOWS = {"povey": _povey_window, "hamming": _hamming_window}


def _next_pow2(value: int) -> int:
    result = 1
    while result < value:
        result *= 2
    return result


def _mel_banks(num_bins: int, fft_size: int, sample_rate: int) -> np.ndarray:
    """Треугольные мел-фильтры по схеме kaldi. Форма: (num_bins, fft_size//2+1)."""
    num_fft_bins = fft_size // 2
    fft_bin_width = sample_rate / fft_size
    nyquist = 0.5 * sample_rate

    mel_low = _mel_scale(LOW_FREQ)
    mel_high = _mel_scale(nyquist)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)

    # Мел-координата центра каждого частотного бина БПФ
    bin_freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)
    bin_mels = _mel_scale(bin_freqs)

    banks = np.zeros((num_bins, num_fft_bins), dtype=np.float64)
    for i in range(num_bins):
        left_mel = mel_low + i * mel_delta
        center_mel = mel_low + (i + 1) * mel_delta
        right_mel = mel_low + (i + 2) * mel_delta
        up = (bin_mels - left_mel) / (center_mel - left_mel)
        down = (right_mel - bin_mels) / (right_mel - center_mel)
        banks[i] = np.maximum(0.0, np.minimum(up, down))

    # kaldi считает фильтры по num_fft_bins бинам; rfft даёт на один больше
    # (частота Найквиста) — добавляем нулевой столбец, чтобы формы сошлись.
    return np.hstack([banks, np.zeros((num_bins, 1), dtype=np.float64)])


def compute_fbank(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    num_mel_bins: int = NUM_MEL_BINS,
    window_type: str = "povey",
) -> np.ndarray:
    """
    Возвращает лог-мел-фильтрбанк формы (num_frames, num_mel_bins), float32.

    waveform — одномерный float32 в диапазоне [-1, 1]. Kaldi исторически
    работает со значениями шкалы int16, поэтому вход домножается на 32768:
    это влияет на абсолютный уровень лог-энергий, и WeSpeaker обучался
    именно в этой шкале.

    `window_type` — "povey" (дефолт, под нашу текущую модель WeSpeaker
    ECAPA-TDNN) или "hamming" (нужен для pyannote/speaker-diarization-
    community-1 embedding: её kaldi.fbank настроен на window_type="hamming",
    это единственное отличие препроцессинга от нашей текущей модели — см.
    output/_pyannote_c1_eval/).
    """
    audio = np.asarray(waveform, dtype=np.float64).reshape(-1) * 32768.0

    frame_length = int(round(sample_rate * FRAME_LENGTH_MS / 1000.0))   # 400
    frame_shift = int(round(sample_rate * FRAME_SHIFT_MS / 1000.0))     # 160
    if len(audio) < frame_length:
        return np.zeros((0, num_mel_bins), dtype=np.float32)

    # snip_edges=True: кадры целиком внутри сигнала, без дополнения по краям
    num_frames = 1 + (len(audio) - frame_length) // frame_shift
    indices = np.arange(frame_length)[None, :] + frame_shift * np.arange(num_frames)[:, None]
    frames = audio[indices]

    # remove_dc_offset: вычитаем среднее покадрово
    frames = frames - frames.mean(axis=1, keepdims=True)

    # Предыскажение: x[i] -= 0.97 * x[i-1], для i=0 берётся сам x[0]
    shifted = np.hstack([frames[:, :1], frames[:, :-1]])
    frames = frames - PREEMPHASIS * shifted

    frames = frames * _WINDOWS[window_type](frame_length)[None, :]

    fft_size = _next_pow2(frame_length)  # 512
    spectrum = np.fft.rfft(frames, n=fft_size, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2)

    banks = _mel_banks(num_mel_bins, fft_size, sample_rate)
    energies = power @ banks.T
    return np.log(np.maximum(energies, EPSILON)).astype(np.float32)


def apply_cmn(features: np.ndarray, valid_frames: int | None = None) -> np.ndarray:
    """
    Cepstral mean normalization: вычитание среднего по оси времени.

    valid_frames ограничивает подсчёт среднего реальными кадрами — это важно,
    когда признаки дополнены нулями до фиксированной длины под статический
    вход NPU: иначе паддинг тянет среднее вниз и портит эмбеддинг.
    """
    if features.shape[0] == 0:
        return features
    limit = features.shape[0] if valid_frames is None else max(1, min(valid_frames, features.shape[0]))
    mean = features[:limit].mean(axis=0, keepdims=True)
    return (features - mean).astype(np.float32)


def fbank_for_npu(
    waveform: np.ndarray,
    target_frames: int,
    sample_rate: int = SAMPLE_RATE,
    num_mel_bins: int = NUM_MEL_BINS,
    window_type: str = "povey",
) -> tuple[np.ndarray, int]:
    """
    Готовит вход фиксированной формы (1, target_frames, num_mel_bins) для NPU.

    Возвращает (тензор, число валидных кадров). NPU требует статических форм,
    поэтому короткие окна дополняются нулями ПОСЛЕ CMN — так паддинг остаётся
    нейтральным нулём в уже центрированном признаковом пространстве.

    `window_type` — см. compute_fbank: "povey" (наша ECAPA-TDNN) или
    "hamming" (community-1 WeSpeakerResNet34).
    """
    features = compute_fbank(waveform, sample_rate, num_mel_bins, window_type=window_type)
    valid = min(len(features), target_frames)
    features = apply_cmn(features, valid_frames=valid)

    out = np.zeros((1, target_frames, num_mel_bins), dtype=np.float32)
    if valid > 0:
        out[0, :valid] = features[:valid]
    return out, valid

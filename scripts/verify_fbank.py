#!/usr/bin/env python3
"""
Сверка numpy-реализации fbank с эталоном torchaudio.

Зачем: src/fbank.py повторяет kaldi вручную, чтобы не тянуть torch в
зависимости проекта. Корректность такой реализации нельзя принимать на веру —
расхождение в препроцессинге тихо ухудшит эмбеддинги говорящих, и это
проявится как «агент путает спикеров», а не как явная ошибка.

Скрипт нужен один раз, на машине, где torch/torchaudio уже установлены
(например, в окружении соседнего проекта). Сам агент их не требует.

    pip install torch torchaudio      # если ещё не стоят
    python scripts/verify_fbank.py

Ожидаемый результат: максимальное абсолютное расхождение порядка 1e-3 и
корреляция > 0.9999. Заметно большее расхождение означает ошибку в
src/fbank.py — тогда диаризацию использовать нельзя до исправления.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fbank import compute_fbank  # noqa: E402


def main() -> int:
    try:
        import torch
        import torchaudio
    except ImportError:
        print("torch/torchaudio не установлены — сверку выполнить нельзя.\n"
              "Это не ошибка агента: он их не требует. Установите их временно, "
              "если хотите проверить численное совпадение.")
        return 2

    rng = np.random.default_rng(0)
    rate = 16000
    t = np.arange(rate * 3) / rate
    # Речеподобный сигнал: несколько гармоник + шум.
    signal = (
        0.30 * np.sin(2 * np.pi * 140 * t)
        + 0.20 * np.sin(2 * np.pi * 430 * t)
        + 0.10 * np.sin(2 * np.pi * 1100 * t)
        + 0.02 * rng.standard_normal(len(t))
    ).astype(np.float32)

    mine = compute_fbank(signal)

    reference = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(signal).unsqueeze(0),
        sample_frequency=rate,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        energy_floor=0.0,
        snip_edges=True,
    ).numpy()

    print(f"Форма numpy:      {mine.shape}")
    print(f"Форма torchaudio: {reference.shape}")
    if mine.shape != reference.shape:
        print("РАСХОЖДЕНИЕ ФОРМ — реализация несовместима.")
        return 1

    diff = np.abs(mine - reference)
    correlation = np.corrcoef(mine.ravel(), reference.ravel())[0, 1]
    print(f"Максимальное расхождение: {diff.max():.6f}")
    print(f"Среднее расхождение:      {diff.mean():.6f}")
    print(f"Корреляция:               {correlation:.8f}")

    if diff.max() < 1e-2 and correlation > 0.9999:
        print("\nOK: numpy-реализация совпадает с kaldi/torchaudio.")
        return 0
    print("\nПРОВАЛ: расхождение слишком велико, диаризация будет деградировать.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

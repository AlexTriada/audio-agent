#!/usr/bin/env python3
"""
Разовая проверка WER на внешнем эталоне (например, тестовый сплит Golos).

Не часть пайплайна и не входит в requirements.txt — использует ту же
openvino_genai.WhisperPipeline, что и src/asr_npu.py, но напрямую, без VAD и
диаризации: сэмплы уже короткие одиночные фразы с эталонным текстом.

    python scripts/eval_wer.py --samples-dir output/_golos_eval/samples --quality fast

Нормализация чисел (num2words, ставится отдельно: pip install num2words —
тот же принцип, что pyarrow в build_cohort.py, не в requirements.txt):
Whisper часто пишет числительные цифрами («60»), а эталон Golos — словами
(«шестьдесят»). Без нормализации это считалось полным несовпадением слова,
хотя распознавание было верным. Не идеально (не подбирает падеж — «шестьюдесятью»
против «60» всё ещё разойдётся), но заметно честнее сырого сравнения.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402
from num2words import num2words  # noqa: E402


def _expand_numbers(tokens: list[str]) -> list[str]:
    """Цифровой токен -> слова («60» -> «шестьдесят»), остальное без изменений."""
    expanded: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            try:
                expanded.extend(num2words(int(tok), lang="ru").replace("-", " ").split())
                continue
            except (ValueError, OverflowError):
                pass
        expanded.append(tok)
    return expanded


def normalize(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return _expand_numbers(text.split())


def word_edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Классическое расстояние Левенштейна на уровне слов."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wf:
        assert wf.getframerate() == 16000, f"ожидался 16 кГц, получено {wf.getframerate()}"
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples-dir", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quality")
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--hotwords", help="имена/термины через запятую — та же подсказка, что в main.py")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    quality = args.quality or cfg["asr"]["quality"]
    model_dir = cfg["asr"]["models"][quality]["dir"]

    samples_dir = Path(args.samples_dir)
    refs = json.loads((samples_dir / "reference.json").read_text(encoding="utf-8"))

    import openvino_genai
    pipe = openvino_genai.WhisperPipeline(model_dir, args.device)

    total_ref_words = 0
    total_errors = 0
    started = time.perf_counter()

    print(f"Модель: {model_dir} ({quality}) на {args.device}\n")
    for name, reference in refs.items():
        audio = read_wav(samples_dir / name)
        raw = pipe.generate(
            audio.tolist(), max_new_tokens=cfg["asr"]["max_new_tokens"],
            language=f"<|{cfg['asr']['language']}|>", task="transcribe", return_timestamps=False,
            **({"hotwords": args.hotwords} if args.hotwords else {}),
        )
        hyp_text = str(raw)

        ref_words, hyp_words = normalize(reference), normalize(hyp_text)
        errors = word_edit_distance(ref_words, hyp_words)
        wer = errors / max(1, len(ref_words))
        total_ref_words += len(ref_words)
        total_errors += errors

        print(f"[{name}] WER={wer:.0%}")
        print(f"  эталон:     {reference}")
        print(f"  распознано: {hyp_text.strip()}")

    elapsed = time.perf_counter() - started
    overall = total_errors / max(1, total_ref_words)
    print(f"\n{'=' * 60}")
    print(f"Итоговый WER: {overall:.1%}  ({total_errors} ошибок из {total_ref_words} слов)")
    print(f"Время: {elapsed:.1f} с на {len(refs)} файлов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

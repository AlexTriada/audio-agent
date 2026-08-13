"""
AS-Norm (Adaptive Symmetric Score Normalization) для эмбеддингов говорящих.

Идея: разная запись даёт разный «базовый уровень» похожести случайных
голосов друг на друга (микрофон, шум, кодек), и единый порог косинусного
расстояния не одинаково хорош для всех записей. AS-Norm нормализует
похожесть пары окон относительно того, насколько каждое из них похоже на
«когорту» — заранее посчитанные эмбеддинги посторонних голосов.

Для пары окон i, j с косинусной похожестью s(i,j):
    z_i(j) = (s(i,j) - mean(s(i, cohort_top_i))) / std(s(i, cohort_top_i))
    z_j(i) = (s(i,j) - mean(s(j, cohort_top_j))) / std(s(j, cohort_top_j))
    as_norm(i,j) = (z_i(j) + z_j(i)) / 2

где cohort_top_i — top_n самых похожих на i эмбеддингов из когорты (не вся
когорта — типовое значение top_n=300, у нас когорта может быть меньше,
тогда берётся min(top_n, len(cohort))).

Никаких новых зависимостей — чистая матричная арифметика numpy. Тяжёлая
часть этой возможности — не код, а сама когорта: см. scripts/build_cohort.py
и его честную оговорку о том, что это грубое приближение на краудсорс-
данных, а не курируемая когорта из академической статьи.

ЗАМЕР: на внешнем эталоне (AMI, см. README) AS-Norm с этой когортой не дал
улучшения в паре с агломеративной кластеризацией (DER не изменился) и
заметно ухудшил результат в паре с HDBSCAN (13.7% -> 36.8%, confusion
подскочил с 2.4с до 155.3с). Похоже, это не совпадение и не только
качество когорты: в реальном рецепте диаризации `wenet-e2e/wespeaker`
(UMAP+HDBSCAN, `examples/voxconverse`) AS-Norm нигде не применяется вместе
с кластеризацией — вероятная причина в том, что AS-Norm может давать
отрицательные «расстояния» (см. диагностику в scripts/eval_der.py), что
ломает метрические свойства, на которые опирается оценка плотности в
HDBSCAN (mutual reachability distance). AS-Norm в экосистеме WeSpeaker,
похоже, применяется отдельно — для верификации голоса (1:1 сравнение), а
не для матрицы близости перед кластеризацией говорящих. Функция оставлена
в проекте как опция для экспериментов на своих записях (мало ли — другая
когорта, другой домен), но НЕ рекомендуется по умолчанию.
"""

from __future__ import annotations

import numpy as np


def as_norm_similarity(vectors: np.ndarray, cohort: np.ndarray, top_n: int = 300) -> np.ndarray:
    """
    (N, N) AS-нормализованная похожесть вместо сырой косинусной.

    vectors, cohort — L2-нормированные эмбеддинги, (N, D) и (M, D).
    """
    n = len(vectors)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    raw = np.clip(vectors @ vectors.T, -1.0, 1.0).astype(np.float64)
    to_cohort = np.clip(vectors @ cohort.T, -1.0, 1.0).astype(np.float64)  # (N, M)

    k = max(1, min(top_n, cohort.shape[0]))
    # Топ-k похожих для каждого вектора: partition дешевле полной сортировки.
    top = np.partition(to_cohort, -k, axis=1)[:, -k:]
    mean = top.mean(axis=1)
    std = top.std(axis=1)
    std = np.where(std < 1e-9, 1e-9, std)  # защита от деления на ноль

    z = (raw - mean[:, None]) / std[:, None]
    symmetric = (z + z.T) / 2.0
    # Диагональ — не 0, а 1: ниже эта матрица используется как similarity
    # в "distance = 1 - similarity" (см. cluster.py::cosine_distances), и
    # self-distance обязана быть нулевой независимо от масштаба z-оценок.
    np.fill_diagonal(symmetric, 1.0)
    return symmetric

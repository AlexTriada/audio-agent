"""
Кластеризация эмбеддингов говорящих: по умолчанию — агломеративная со
средней связью по косинусной метрике, с остановкой по абсолютному порогу
расстояния; опционально — HDBSCAN (`method="hdbscan"`, требует
scikit-learn, ставится вручную — см. requirements.txt) — плотностная
кластеризация, где число и размер кластеров определяет сама плотность
точек, без ручного порога расстояния. Плюс AS-Norm (`cohort=...`, требует
построенной когорты, см. `src/asnorm.py`) — нормализация похожести
относительно посторонних голосов.

Агломеративная часть реализована на numpy вместо scikit-learn сознательно:
из всего пакета для неё использовались бы ровно две функции. HDBSCAN и
AS-Norm — не default: замер DER на внешнем эталоне (AMI, README) не
показал улучшения над агломеративной кластеризацией, а AS-Norm с
построенной здесь когортой (краудсорс-датасет, не курируемая когорта из
статьи) временами заметно хуже. Код остаётся в проекте как опция для
экспериментов на своих записях, но не тянет тяжёлые пакеты по умолчанию —
`sklearn`/`umap` импортируются лениво внутри функций, только когда
`method="hdbscan"`/`use_umap=True` запрошены явно.

Почему остановка по порогу расстояния, а не по силуэту. Силуэт — метрика
относительная и инвариантная к масштабу: он оценивает, насколько разделение
чётче внутрикластерного разброса, но не знает, «далеко» ли кластеры в
абсолютных единицах. На практике это ломает главный случай — запись одного
человека. Замер на изотропном облаке из одной точки-центра даёт силуэт 0.66
при разрезе надвое: формально «отличное» разделение случайного шума на две
половины. Любой порог по силуэту, который отсечёт этот случай, заодно
отсечёт и настоящих двух говорящих.

Эмбеддинги ECAPA живут в откалиброванном пространстве: косинусная близость
внутри одного голоса устойчиво выше, чем между разными. Поэтому критерий
здесь абсолютный — сливать кластеры, пока расстояние между ними меньше
порога. Для одного говорящего всё сольётся в один кластер естественным
образом, без специальных случаев.
"""

from __future__ import annotations

import numpy as np

# Больше этого числа окон в подбор не идёт: алгоритм O(n^3) по времени.
MAX_FIT_POINTS = 600

# Косинусное расстояние (1 - similarity), выше которого голоса считаются
# разными. 0.55 соответствует близости 0.45. Значение консервативное: для
# WeSpeaker ECAPA на VoxCeleb близость внутри голоса обычно 0.6-0.8, между
# разными голосами 0.1-0.3, так что порог лежит в зазоре между режимами.
# При записях с сильным шумом или далёким микрофоном разумно поднять.
DEFAULT_THRESHOLD = 0.55


def cosine_distances(vectors: np.ndarray) -> np.ndarray:
    """Матрица косинусных расстояний. Векторы должны быть нормированы."""
    similarity = np.clip(vectors @ vectors.T, -1.0, 1.0)
    distances = 1.0 - similarity
    np.fill_diagonal(distances, 0.0)
    return distances


def agglomerate(
    distances: np.ndarray,
    stop_clusters: int | None = None,
    threshold: float | None = None,
    max_clusters: int | None = None,
) -> np.ndarray:
    """
    Агломеративная кластеризация со средней связью.

    stop_clusters — сливать ровно до этого числа кластеров (когда число
                    говорящих известно точно);
    threshold     — иначе сливать, пока минимальное расстояние между
                    кластерами не превысит порог;
    max_clusters  — жёсткий потолок: пока кластеров больше, слияние
                    продолжается даже при превышении порога.

    Используется тождество для средней связи: сумма попарных расстояний
    объединённого кластера до любого другого равна сумме соответствующих
    сумм. Это позволяет пересчитывать средние расстояния, не обращаясь к
    исходным точкам.
    """
    count = len(distances)
    if count == 0:
        return np.zeros(0, dtype=int)
    if count == 1:
        return np.zeros(1, dtype=int)

    sums = distances.astype(np.float64).copy()
    sizes = np.ones(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    members: list[list[int]] = [[i] for i in range(count)]
    remaining = count

    while remaining > 1:
        if stop_clusters is not None and remaining <= stop_clusters:
            break

        index = np.where(active)[0]
        block = sums[np.ix_(index, index)] / np.outer(sizes[index], sizes[index])
        np.fill_diagonal(block, np.inf)

        flat = int(np.argmin(block))
        left_local, right_local = divmod(flat, len(index))
        smallest = float(block[left_local, right_local])

        if stop_clusters is None and threshold is not None:
            over_cap = max_clusters is not None and remaining > max_clusters
            if smallest > threshold and not over_cap:
                break

        left, right = int(index[left_local]), int(index[right_local])
        if left == right:
            break

        sums[left, :] += sums[right, :]
        sums[:, left] += sums[:, right]
        sums[left, left] = 0.0
        sizes[left] += sizes[right]
        members[left] = members[left] + members[right]
        active[right] = False
        remaining -= 1

    labels = np.zeros(count, dtype=int)
    for cluster_id, root in enumerate(np.where(active)[0]):
        labels[members[root]] = cluster_id
    return labels


def _centroid(vectors: np.ndarray) -> np.ndarray:
    centroid = vectors.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 1e-9 else centroid


def absorb_small_clusters(
    vectors: np.ndarray,
    labels: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    min_windows: int = 3,
    min_share: float = 0.04,
    distinct_margin: float = 0.10,
) -> np.ndarray:
    """
    Растворяет кластеры, слишком мелкие, чтобы быть отдельным говорящим —
    но только если они при этом не выделяются акустически.

    Оба условия нужны, и это показал замер на реальных записях.

    Мелкий И невыразительный — мусор. На записи со 164 с речи (124 окна)
    порог расстояния выделял, помимо двух настоящих голосов, ещё два
    кластера по 2 окна: расстояние до основных было чуть выше порога, а
    разница основного тона — около нуля. Такие окна появляются на кашле,
    смехе, обрывках слов и наложении голосов. В отчёте они превращаются в
    «обнаружено 4 говорящих», что хуже небольшой ошибки в границах.

    Мелкий, но выразительный — настоящий человек, сказавший одну фразу.
    На другой записи второй голос дал ровно одно окно, но стоял на
    расстоянии 0.718 при разнице основного тона 72 Гц. Поглощать его
    только за малый размер — значит терять участника разговора.

    Поэтому мелкий кластер сохраняется, если он удалён от ближайшего
    крупного дальше, чем threshold + distinct_margin. Окна поглощённых
    кластеров переназначаются ближайшему центроиду, речь не теряется.
    """
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) < 2:
        return labels

    floor = max(min_windows, int(np.ceil(min_share * len(labels))))
    large = [c for c, n in zip(unique, counts) if n >= floor]
    if not large:
        large = [unique[int(np.argmax(counts))]]

    large_centroids = np.asarray([_centroid(vectors[labels == c]) for c in large])

    keep = list(large)
    for cluster_id, size in zip(unique, counts):
        if cluster_id in keep:
            continue
        distance = 1.0 - float(np.max(_centroid(vectors[labels == cluster_id]) @ large_centroids.T))
        if distance >= threshold + distinct_margin:
            keep.append(cluster_id)   # мал, но явно другой голос

    if len(keep) == len(unique):
        return labels

    keep = np.asarray(sorted(keep))
    centroids = np.asarray([_centroid(vectors[labels == c]) for c in keep])

    updated = labels.copy()
    small = ~np.isin(labels, keep)
    updated[small] = keep[np.argmax(vectors[small] @ centroids.T, axis=1)]

    remap = {old: new for new, old in enumerate(sorted(set(updated.tolist())))}
    return np.asarray([remap[v] for v in updated], dtype=int)


def merge_to_k(
    vectors: np.ndarray,
    labels: np.ndarray,
    k: int,
    min_share: float = 0.15,
    min_windows: int = 2,
) -> np.ndarray:
    """
    Сводит уже посчитанные кластеры к k штукам, растворяя мелкие в крупных.

    Нужен, когда число говорящих известно точно (`--num-speakers`), но
    жадное слияние «сразу до k» (`agglomerate(..., stop_clusters=k)`)
    на реальной записи может слепить не тех: порядок пар, которые
    сливаются первыми, определяется локальной близостью соседних окон, а
    не итоговой похожестью говорящих.

    Слияния строго по ближайшим центроидам тоже недостаточно, и это видно
    на замере. Два похожих голоса ближе друг к другу, чем к постороннему
    шуму: на проверенной записи естественные кластеры были 69, 7, 4 и 20
    окон (первые два — один человек, 20 — второй, 4 — шум), и слияние по
    близости при k=2 давало 96 и 4. То есть второй настоящий участник
    растворялся в первом, а «вторым говорящим» становились четыре окна
    шума — его реплики уходили не тому человеку. Правило по близости
    ошибается именно там, где задача сложная: чем более похожи голоса,
    тем охотнее оно их сливает.

    Поэтому правило двухрежимное. Кластер, несущий заметную долю записи, —
    это участник разговора, и его нельзя растворять, пока есть более мелкий
    кандидат: сначала уходят кластеры мельче `min_share` от самого крупного
    (доля от крупнейшего, а не от общего числа окон, — чтобы порог не зависел
    от того, сколько кластеров нашлось). Когда все выжившие сопоставимы по
    размеру, решает близость — прежнее поведение. На тех же данных это даёт
    80 и 20, что совпадает с проверкой записи на слух.
    """
    labels = labels.copy()
    while len(np.unique(labels)) > k:
        unique, counts = np.unique(labels, return_counts=True)
        centroids = np.asarray([_centroid(vectors[labels == c]) for c in unique])
        dist = 1.0 - np.clip(centroids @ centroids.T, -1.0, 1.0)
        np.fill_diagonal(dist, np.inf)

        floor = max(min_windows, int(np.ceil(min_share * counts.max())))
        small = np.where(counts < floor)[0]
        if len(small):
            # Самый мелкий кластер уходит к своему ближайшему соседу.
            source = int(small[np.argmin(counts[small])])
            target = int(np.argmin(dist[source]))
        else:
            # Все кластеры сопоставимы — сливаем ближайшую пару.
            target, source = np.unravel_index(np.argmin(dist), dist.shape)
        labels[labels == unique[source]] = unique[target]

    remap = {old: new for new, old in enumerate(sorted(set(labels.tolist())))}
    return np.asarray([remap[v] for v in labels], dtype=int)


def _reassign_noise(vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Переназначает шумные окна (метка -1 от HDBSCAN) ближайшему кластеру.

    В отличие от агломеративной схемы, у HDBSCAN есть явная категория «не
    похоже ни на один кластер» — но SpeakerSegment такой возможности не
    предусматривает, каждое окно обязано получить какого-то говорящего.
    Тот же приём, что уже применяется к поглощённым кластерам в
    absorb_small_clusters: назначить ближайший по косинусу центроид.
    """
    noise = labels == -1
    if not noise.any():
        return labels
    clusters = [c for c in np.unique(labels) if c != -1]
    if not clusters:
        # Всё шум — HDBSCAN не нашёл ни одного плотного кластера, это
        # эквивалент «один говорящий» в агломеративной схеме.
        return np.zeros_like(labels)

    centroids = np.asarray([_centroid(vectors[labels == c]) for c in clusters])
    updated = labels.copy()
    updated[noise] = np.asarray(clusters)[np.argmax(vectors[noise] @ centroids.T, axis=1)]
    return updated


def silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    """
    Средний силуэт по предвычисленной матрице расстояний.

    Для выбора числа кластеров не используется (см. пояснение в шапке
    модуля), но остаётся полезным как показатель уверенности разделения
    в отчёте: близкое к нулю значение означает, что голоса разделились
    неуверенно.
    """
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0

    scores = np.zeros(len(labels), dtype=np.float64)
    for i in range(len(labels)):
        own = labels[i]
        same = labels == own
        same[i] = False
        if not same.any():
            continue
        a = distances[i, same].mean()
        b = min(distances[i, labels == other].mean() for other in unique if other != own)
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(scores.mean())


def _umap_reduce(vectors: np.ndarray, n_components: int) -> np.ndarray:
    """
    Снижает размерность эмбеддингов перед HDBSCAN (метрика — косинусная,
    как и у исходных векторов; результат используется для евклидовой
    кластеризации в приведённом пространстве — стандартная связка
    UMAP+HDBSCAN).

    Замерено: импорт ~7с + первый прогон ~7с из-за JIT-компиляции в numba —
    итого ~14-25с. Внутри ОДНОГО процесса второй вызов почти бесплатен
    (кэш JIT в памяти, ~0.15с), но кэш numba на диске между процессами
    здесь не спасает: отдельный запуск `python main.py ...` — это всегда
    новый процесс, и цена ложится на КАЖДЫЙ такой запуск с use_umap=True,
    не один раз на машину. Проверено эмпирически (не предположение).
    Поэтому шаг строго опциональный, не включён по умолчанию: разумен для
    многочасовых записей с тысячами окон, где 15-25с — малая доля общего
    времени обработки; неразумен для повторного тестирования на коротких
    файлах, где это ощутимый налог на каждый прогон.
    """
    import umap

    n_neighbors = max(2, min(15, len(vectors) - 1))
    reducer = umap.UMAP(
        n_components=min(n_components, len(vectors) - 1),
        n_neighbors=n_neighbors,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(vectors)


def _cluster_hdbscan(
    vectors: np.ndarray,
    distances: np.ndarray,
    min_windows: int,
    use_umap: bool,
    umap_components: int,
) -> np.ndarray:
    """
    HDBSCAN — плотностная кластеризация: число и размер кластеров решает
    сама плотность точек, порог расстояния (threshold) здесь не участвует.
    Требует scikit-learn (см. пояснение в шапке модуля).
    """
    from sklearn.cluster import HDBSCAN

    min_cluster_size = max(2, min_windows)
    if use_umap and len(vectors) > umap_components + 1:
        reduced = _umap_reduce(vectors, umap_components)
        labels = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(reduced)
    else:
        labels = HDBSCAN(
            min_cluster_size=min_cluster_size, metric="precomputed", copy=True,
        ).fit_predict(distances.astype(np.float64))
    return _reassign_noise(vectors, labels)


def cluster_speakers(
    vectors: np.ndarray,
    max_speakers: int = 6,
    num_speakers: int | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    method: str = "agglomerative",
    use_umap: bool = False,
    umap_components: int = 5,
    cohort: np.ndarray | None = None,
    as_norm_top_n: int = 300,
) -> tuple[np.ndarray, float]:
    """
    Возвращает (метки кластеров, силуэт как показатель уверенности).

    Силуэт возвращается только для диагностики; решение о числе говорящих
    при method="agglomerative" принимается по абсолютному порогу
    расстояния. При method="hdbscan" порог не используется вовсе — решает
    плотность точек (см. _cluster_hdbscan); use_umap/umap_components имеют
    смысл только вместе с "hdbscan".

    cohort — эмбеддинги посторонних голосов для AS-Norm (src/asnorm.py).
    Если задан, матрица расстояний строится из AS-нормализованной похожести
    вместо сырой косинусной. ВАЖНО: `threshold` в этом случае — уже не
    косинусное расстояние (диапазон примерно 0-2), а z-подобная величина
    (обычно шире, может выходить за 0-2) — вызывающий код обязан передать
    подходящее значение (см. diarization.as_norm_threshold в config.yaml),
    а не полагаться на DEFAULT_THRESHOLD, откалиброванный под косинус.
    """
    count = len(vectors)
    if count == 0:
        return np.zeros(0, dtype=int), 0.0
    if count == 1:
        return np.zeros(1, dtype=int), 0.0

    # Подбор на подвыборке, если окон слишком много для O(n^3) — актуально
    # и для HDBSCAN: сама библиотека справилась бы с бОльшим числом точек,
    # но подвыборка нужна ради общего с агломеративной веткой поведения
    # (одинаковый потолок стоимости на очень длинных записях).
    fit_index = (
        np.linspace(0, count - 1, MAX_FIT_POINTS).astype(int)
        if count > MAX_FIT_POINTS else np.arange(count)
    )
    fit_vectors = vectors[fit_index]
    if cohort is not None and len(cohort) > 0:
        from .asnorm import as_norm_similarity
        distances = 1.0 - as_norm_similarity(fit_vectors, cohort, top_n=as_norm_top_n)
    else:
        distances = cosine_distances(fit_vectors)

    if method == "hdbscan":
        labels = _cluster_hdbscan(fit_vectors, distances, min_windows=3, use_umap=use_umap, umap_components=umap_components)
        if num_speakers is not None:
            k = max(1, min(int(num_speakers), len(fit_vectors)))
            found = len(np.unique(labels))
            if found > k:
                labels = merge_to_k(fit_vectors, labels, k)
            elif found < k:
                # HDBSCAN не нашёл столько кластеров, сколько запрошено —
                # тот же откат, что и в агломеративной ветке ниже.
                labels = agglomerate(distances, stop_clusters=k)
    elif num_speakers is not None:
        k = max(1, min(int(num_speakers), len(fit_vectors)))
        # Естественные кластеры по порогу, затем слияние по центроидам до k
        # (см. docstring merge_to_k) — не жадное слияние прямо до k.
        labels = agglomerate(distances, threshold=threshold, max_clusters=max(max_speakers, k))
        labels = absorb_small_clusters(fit_vectors, labels, threshold=threshold)
        natural_count = len(np.unique(labels))
        if natural_count > k:
            labels = merge_to_k(fit_vectors, labels, k)
        elif natural_count < k:
            # Естественных кластеров меньше, чем запрошено (голоса слишком
            # похожи по порогу) — гарантированно разделить на k можно только
            # жадным слиянием прямо до k, без опоры на порог.
            labels = agglomerate(distances, stop_clusters=k)
    else:
        labels = agglomerate(distances, threshold=threshold, max_clusters=max_speakers)
        # Число говорящих не задано — отсеиваем кластеры-однодневки.
        # Когда пользователь указал --num-speakers, его слово важнее.
        labels = absorb_small_clusters(fit_vectors, labels, threshold=threshold)

    confidence = silhouette(distances, labels)

    if len(fit_index) == count:
        return labels.astype(int), confidence

    # Окна, не участвовавшие в подборе, получают метку ближайшего центроида.
    centroids = []
    for cluster_id in np.unique(labels):
        centroid = fit_vectors[labels == cluster_id].mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids.append(centroid / norm if norm > 1e-9 else centroid)
    similarity = vectors @ np.asarray(centroids).T
    return np.argmax(similarity, axis=1).astype(int), confidence

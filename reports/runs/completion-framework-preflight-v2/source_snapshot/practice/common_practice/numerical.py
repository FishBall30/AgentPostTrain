"""NumPy reference implementations with explicit undefined-case handling."""
import math
import numpy as np


def _finite_array(values, ndim=None):
    raw = np.asarray(values)
    if raw.dtype.kind not in 'iuf' or (ndim is not None and raw.ndim != ndim):
        raise ValueError('expected a numeric array with the documented dimensions')
    array = raw.astype(np.float64)
    if not np.isfinite(array).all() or array.size == 0:
        raise ValueError('expected nonempty finite values')
    return array


def softmax(logits, axis=-1):
    x = _finite_array(logits)
    if x.ndim == 0:
        raise ValueError('softmax requires at least one axis')
    with np.errstate(over='ignore', under='ignore'):
        shifted = x - x.max(axis=axis, keepdims=True)
        exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def cross_entropy(logits, labels):
    x = _finite_array(logits, 2)
    y = np.asarray(labels)
    if y.dtype.kind not in 'iu' or y.shape != (len(x),) or np.any(y < 0) or np.any(y >= x.shape[1]):
        raise ValueError('labels must be one valid integer class per row')
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        try:
            shifted = x - x.max(axis=1, keepdims=True)
            losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(x)), y]
            return float(np.mean(losses))
        except FloatingPointError as exc:
            raise ValueError('loss exceeds representable float64 range') from exc


def exact_auc(labels, scores):
    """Mann-Whitney average ranks, O(n log n); single class returns None."""
    y, s = np.asarray(labels), _finite_array(scores, 1)
    if y.shape != s.shape or y.dtype.kind not in 'biu' or not np.isin(y, [0, 1]).all():
        raise ValueError('labels must be binary with the same shape as scores')
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(s, kind='stable')
    ranks = np.empty(len(y), dtype=float)
    cursor = 0
    while cursor < len(y):
        stop = cursor + 1
        while stop < len(y) and s[order[stop]] == s[order[cursor]]:
            stop += 1
        ranks[order[cursor:stop]] = (cursor + 1 + stop) / 2
        cursor = stop
    return float((ranks[y == 1].sum() - positives*(positives+1)/2) / (positives*negatives))


def info_nce(queries, keys, temperature=0.1):
    """Diagonal paired positives, L2 normalization, one-way in-batch loss."""
    q, k = _finite_array(queries, 2), _finite_array(keys, 2)
    if q.shape != k.shape or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('matched pair shape and positive finite temperature required')
    def normalize(a):
        scale = np.abs(a).max(axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError('zero embeddings have no cosine direction')
        a = a / scale
        return a / np.sqrt((a*a).sum(axis=1, keepdims=True))
    return cross_entropy((normalize(q) @ normalize(k).T)/temperature, np.arange(len(q)))


def kmeans(points, clusters, seed=42, max_iter=100, tol=1e-6):
    """Lloyd updates; empty centers stay unchanged, without claiming k occupied groups."""
    x = _finite_array(points, 2)
    if type(clusters) is not int or not 1 <= clusters <= len(x):
        raise ValueError('clusters must be in [1, n]')
    if type(max_iter) is not int or max_iter < 1 or not math.isfinite(tol) or tol < 0:
        raise ValueError('invalid stopping conditions')
    centers = x[np.random.default_rng(seed).choice(len(x), clusters, replace=False)].copy()
    converged = False
    try:
        with np.errstate(over='raise', invalid='raise'):
            for iteration in range(1, max_iter+1):
                distances = ((x[:, None] - centers[None, :])**2).sum(axis=2)
                labels = distances.argmin(axis=1)
                updated = np.stack([x[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                                    for i in range(clusters)])
                shift = float(np.linalg.norm(updated-centers, axis=1).max())
                centers = updated
                if shift <= tol:
                    converged = True
                    break
            distances = ((x[:, None] - centers[None, :])**2).sum(axis=2)
            labels = distances.argmin(axis=1)
            inertia = float(distances[np.arange(len(x)), labels].sum())
    except FloatingPointError as exc:
        raise ValueError('squared-distance arithmetic exceeds float64 range') from exc
    return {'centers': centers, 'labels': labels, 'inertia': inertia, 'iterations': iteration,
            'converged': converged, 'empty_clusters': [i for i in range(clusters) if not np.any(labels == i)]}


def sampling_probs(logits, temperature=1.0, top_k=None, top_p=1.0):
    """Filter logits -> probabilities. Ties use original token index, no RNG hidden."""
    x = _finite_array(logits, 1)
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    if isinstance(top_p, bool) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError('top_p must be in (0, 1]')
    if top_k is None:
        top_k = len(x)
    if type(top_k) is not int or not 1 <= top_k <= len(x):
        raise ValueError('top_k must be an integer in [1, vocabulary size]')
    order = np.argsort(-x, kind='stable')[:top_k]
    # Subtract max before dividing, so a large common logit offset is harmless.
    with np.errstate(over='ignore'):
        scaled = (x[order] - x[order[0]]) / temperature
    weights = np.exp(scaled)
    weights /= weights.sum()
    # Keep the token that first takes cumulative mass across p.
    keep = np.cumsum(weights) - weights < top_p
    keep[0] = True
    result = np.zeros(len(x))
    result[order[keep]] = weights[keep] / weights[keep].sum()
    return result


def sample_token(logits, rng, **kwargs):
    if not isinstance(rng, np.random.Generator):
        raise TypeError('caller must supply a NumPy Generator')
    probabilities = sampling_probs(logits, **kwargs)
    return int(rng.choice(len(probabilities), p=probabilities))

"""Bidirectional Viterbi reference for the circular bit stream in FORMAT.md.

Supply costs[t, w] for each step and full codebook index w in stream order.
For instance, a 16-bit scalar codebook has 256 rows of 65536 costs per tile.
The returned indices include the overlapping bits, before byte packing.
"""

import numpy as np


def _sweep(rows, bits, reverse, boundary):
    # A codebook index is an edge between its prefix and suffix. Adjacent
    # indices share all but 'bits' bits, so only that overlap needs a score.
    size = rows.shape[1]
    count = size >> bits
    scores = np.zeros(count)
    if boundary is not None:
        scores.fill(np.inf)
        scores[boundary] = 0
    states = np.arange(count)
    ends = states
    pointers = []
    for row in rows:
        if reverse:
            # Group by prefix, minimizing over the appended bits.
            choices = (row.reshape(-1, count) + scores).reshape(count, -1)
            digit = choices.argmin(axis=1)
            edges = (states << bits) | digit
            scores = choices[states, digit]
            ends = ends[edges % count]
        else:
            # Group by suffix, minimizing over the dropped bits.
            choices = (row.reshape(count, -1) + scores[:, None]).reshape(-1, count)
            digit = choices.argmin(axis=0)
            edges = digit * count + states
            scores = choices[digit, states]
            ends = ends[edges >> bits]
        pointers.append(edges)
    return scores, ends, pointers


def search(costs, bits, *, boundary=None):
    """Return (indices, used_bridge) for a closed path.

    With a fixed initial/final overlap, the result minimizes the supplied
    additive costs exactly. With free ends, only the best prefix and suffix
    per midpoint survive. This is a heuristic for the circular problem.
    """
    costs = np.asarray(costs)
    if costs.ndim != 2 or len(costs) < 2 or not np.isfinite(costs).all():
        raise ValueError("expected at least two rows of finite costs")
    size = costs.shape[1]
    if size & (size - 1) or bits < 1 or (1 << bits) >= size:
        raise ValueError("expected a power-of-two codebook with overlapping indices")
    count = size >> bits
    if boundary is not None and not 0 <= boundary < count:
        raise ValueError("boundary outside the overlap range")

    mid = len(costs) // 2
    return _join(costs[:mid], costs[mid:], bits, count, boundary)


def _join(first, second, bits, count, boundary):
    left, starts, prev = _sweep(first, bits, False, boundary)
    right, stops, nxt = _sweep(second[::-1], bits, True, boundary)
    total = left + right
    closed = np.where(starts == stops, total, np.inf)
    join = int(closed.argmin())
    if not np.isfinite(closed[join]):
        if boundary is not None:
            raise ValueError("no finite path for the specified boundary")
        # Pin the best unconstrained midpoint and solve around the other
        # side of the ring. Rotate the indices back into stream order.
        del prev, nxt
        path, _ = _join(second, first, bits, count, int(total.argmin()))
        return np.roll(path, len(first)), True

    mid = len(first)
    path = np.empty(mid + len(second), dtype=np.int64)
    state = join
    for t in range(mid - 1, -1, -1):
        path[t] = prev[t][state]
        state = path[t] >> bits
    state = join
    for t, edges in enumerate(reversed(nxt), mid):
        path[t] = edges[state]
        state = path[t] % count
    return path, False

# Comparing circular trellis searches

Run `python -m unittest discover -s tests -p test_trellis_search.py` from the
repository root with NumPy installed. The tests use synthetic costs. They
need no GPU, checkpoint or encoder binary.

[trellis_search.py](trellis_search.py) isolates the path search from codebook
generation, scale selection and packing. To compare a candidate search, give
both implementations the same cost table in [stream order](../FORMAT.md#decode).
For a 20-bit quad codebook the shape is (64, 2**20) and each step adds 3,
4 or 5 bits. A float32 table for one such tile takes 256 MiB.

```python
from benchmarks.trellis_search import search
import numpy as np

path, used_bridge = search(costs, bits)
overlaps = costs.shape[1] >> bits
assert np.array_equal(path >> bits, np.roll(path, 1) % overlaps)
score = costs[np.arange(len(path)), path].sum(dtype=np.float64)
```

The overlap check includes the last-to-first transition. Compare scores as
well as indices because tied paths can use different bits.

The forward and reverse sweeps each keep one survivor per midpoint overlap.
A pair closes when its outer ends match. If none closes, the bridge pins the
cheapest midpoint and solves the rotated problem with that boundary fixed.
This can miss the globally best cycle. For an exact comparison conditional
on a candidate's starting overlap, pass `boundary=int(candidate[0]) >> bits`.
The tests check this constrained result against exhaustive enumeration on
small rings. These scores measure only the supplied additive objective.

## GB10 CUDA implementation

The [q7x V22 kernels and measurements](q7x_sm121/) cover the device side of
the GB10 experiment. The Python search above illustrates the join and
fallback on supplied costs. It does not model the CUDA candidate selection,
precision, cache or scale search.

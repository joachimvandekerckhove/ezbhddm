"""Run from src on Linux. Seed all three RNGs for this test only."""
import ctypes
import hashlib
from unittest.mock import patch

import numpy as np
import pyjags
import simulation


def replay(criterion):
    np.random.seed(15)
    ctypes.CDLL(None).srand(1)
    design = simulation.Hddm_Design(20, 40, np.arange(20) % 2, criterion)
    model = pyjags.Model
    with patch.object(pyjags, "Model", side_effect=lambda **kw: model(seed=15, **kw)):
        design.run(1, False)
    assert design.errorctr == 0 and np.isfinite(design.estimate.betaweight)
    assert design.samples["betaweight"].shape == (1, 400, 4)
    assert design.data.rt.size == 800
    digest = hashlib.sha256()
    for values in (design.data.rt, design.data.accuracy,
                   *(design.samples[key] for key in sorted(design.samples))):
        assert np.isfinite(values).all()
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


if __name__ == "__main__":
    for criterion in ("drift", "bound", "nondt"):
        first = replay(criterion)
        assert replay(criterion) == first, criterion
        print(criterion, first)

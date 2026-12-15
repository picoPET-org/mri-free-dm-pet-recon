import numpy as np
import pytest

parallelproj = pytest.importorskip("parallelproj")


def test_adjointness_on_cpu():
    from petrecon.projector import get_projector
    p = get_projector("cpu")
    rng = np.random.default_rng(0)
    x = rng.random((128, 128, 1)).astype(np.float32)
    y = rng.random(p.forward(x).shape).astype(np.float32)
    p.multiplicative_corrections = rng.random(y.shape).astype(np.float32)
    lhs, rhs = float((p.forward(x) * y).sum()), float((x * p.adjoint(y)).sum())
    assert abs(lhs - rhs) / abs(lhs) < 1e-4

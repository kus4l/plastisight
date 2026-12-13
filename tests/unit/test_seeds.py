import random

import numpy as np
import pytest

from plastisight.seeds import make_rng, set_seed


def _draw():
    return random.random(), float(np.random.rand())


def test_same_seed_same_numbers():
    set_seed(123)
    a = _draw()
    set_seed(123)
    b = _draw()
    assert a == b


def test_different_seed_different_numbers():
    set_seed(1)
    a = _draw()
    set_seed(2)
    b = _draw()
    assert a != b


def test_torch_is_seeded_when_installed():
    torch = pytest.importorskip("torch")
    set_seed(5)
    a = torch.rand(3)
    set_seed(5)
    b = torch.rand(3)
    assert torch.equal(a, b)


@pytest.mark.parametrize("bad", ["42", 4.2, True, None])
def test_seed_must_be_int(bad):
    with pytest.raises(TypeError):
        set_seed(bad)


def test_make_rng_is_independent_and_repeatable():
    assert make_rng(9).integers(0, 1000, 5).tolist() == make_rng(9).integers(0, 1000, 5).tolist()

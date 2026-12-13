import pytest

from plastisight.device import pick_device


def test_auto_returns_valid_device():
    assert pick_device("auto") in {"cuda", "mps", "cpu"}


def test_cpu_always_available():
    assert pick_device("cpu") == "cpu"
    assert pick_device("CPU") == "cpu"


def test_invalid_name_rejected():
    with pytest.raises(ValueError):
        pick_device("tpu")


def test_unavailable_device_raises_instead_of_silent_fallback():
    # On a machine without CUDA, asking for cuda must fail loudly.
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if has_cuda:
        pytest.skip("this machine has CUDA")
    with pytest.raises(RuntimeError):
        pick_device("cuda")

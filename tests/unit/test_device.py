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


def test_cuda_build_problem_detects_cpu_torch_on_gpu_machine(monkeypatch):
    import plastisight.device as dev

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dev, "nvidia_gpu_present", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    msg = dev.cuda_build_problem()
    assert msg and "torchvision" in msg
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert dev.cuda_build_problem() is None


def test_no_warning_without_nvidia_gpu(monkeypatch):
    import plastisight.device as dev

    monkeypatch.setattr(dev, "nvidia_gpu_present", lambda: False)
    assert dev.cuda_build_problem() is None


def test_nvidia_gpu_present_runs_without_error():
    from plastisight.device import nvidia_gpu_present

    assert isinstance(nvidia_gpu_present(), bool)

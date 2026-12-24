"""Choose where models run: NVIDIA GPU (cuda), Apple GPU (mps) or CPU.

``device: auto`` in the config picks the best one available, so the same config works on the
RTX 2060 PC, the M3 MacBook and Google Colab.
"""

from __future__ import annotations

VALID = {"auto", "cuda", "mps", "cpu"}


def pick_device(preference: str = "auto") -> str:
    """Return ``"cuda"``, ``"mps"`` or ``"cpu"``.

    If a specific device is asked for but is not available we raise an error instead of silently
    falling back, so a run never claims to have used hardware it did not use.
    """
    preference = preference.lower()
    if preference not in VALID:
        raise ValueError(f"device must be one of {sorted(VALID)}, got {preference!r}")
    try:
        import torch
    except ImportError:
        if preference in ("auto", "cpu"):
            return "cpu"
        raise RuntimeError(
            f"device={preference!r} requested but PyTorch is not installed"
        ) from None

    cuda_ok = torch.cuda.is_available()
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if preference == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if preference == "cuda" and not cuda_ok:
        raise RuntimeError("device='cuda' requested but no CUDA GPU is available")
    if preference == "mps" and not mps_ok:
        raise RuntimeError("device='mps' requested but Apple GPU (MPS) is not available")
    return preference


def nvidia_gpu_present() -> bool:
    """True if the NVIDIA driver reports at least one GPU (``nvidia-smi -L``), whatever
    PyTorch build is installed."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return False
    try:
        out = subprocess.run(
            [exe, "-L"], capture_output=True, encoding="utf-8", errors="replace", timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in (out.stdout or "")


def cuda_build_problem() -> str | None:
    """A warning if this machine has an NVIDIA GPU but PyTorch cannot use it.

    The usual cause: installing a package that depends on torchvision pulled a CPU-only PyTorch
    from PyPI over the CUDA build. Training would then silently run on the CPU, about 50x slower.
    Returns None when everything is fine (or there is no NVIDIA GPU).
    """
    if not nvidia_gpu_present():
        return None
    try:
        import torch
    except ImportError:
        return "An NVIDIA GPU is present but PyTorch is not installed."
    if torch.cuda.is_available():
        return None
    return (
        f"An NVIDIA GPU is present but PyTorch {torch.__version__} cannot use it "
        f"(CUDA build: {torch.version.cuda}). Reinstall the CUDA build of torch AND torchvision "
        "together; see docs/setup.md, 'Fix: CUDA not available'."
    )

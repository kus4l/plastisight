# Setup

PlastiSight runs on three machines. Use the same repository and configs on all of them.

| Machine | Use it for |
|---|---|
| Windows 10 PC, RTX 2060 6 GB, 16 GB RAM (native Windows) | Training the detector and logo model, full evaluation runs |
| MacBook M3, 8 GB | Writing code, running tests, the dashboard, small inference checks |
| Google Colab (free) | Backup only, for runs that do not fit in 6 GB of VRAM |

## 1. Windows 10 PC (native Windows, no WSL)

See decision D011 in `docs/decisions.md` for why we use native Windows. All commands below are for
**PowerShell**.

1. **NVIDIA driver:** install the latest Game Ready or Studio driver for the RTX 2060 from
   nvidia.com. You do not need to install the CUDA Toolkit separately; the PyTorch wheels include
   the CUDA libraries they need. Check with:
   ```powershell
   nvidia-smi
   ```
2. **Python 3.11:** download the Windows installer (64-bit) for the latest Python 3.11 release from
   python.org. In the installer tick **"Add python.exe to PATH"** and click
   **"Disable path length limit"** at the end. Check with:
   ```powershell
   py -3.11 --version
   ```
3. **Git for Windows** from git-scm.com (defaults are fine). Then tell git not to change line
   endings in this repo's files:
   ```powershell
   git config --global core.autocrlf false
   ```
4. **Allow the venv activation script** (one time):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
5. **Clone and create the virtual environment.** Use a short path without spaces, for example
   `C:\fyp`, because some ML tools have trouble with long paths or spaces (OneDrive folders such as
   Desktop or Documents can also slow down reading many images, so avoid them):
   ```powershell
   mkdir C:\fyp; cd C:\fyp
   git clone https://github.com/kus4l/plastisight.git
   cd plastisight
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
6. **PyTorch with CUDA. Install torch and torchvision together, before anything else.**
   ```powershell
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
   pip install -e ".[dev,ml]" -c constraints\torch-cu121.txt
   python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
   ```
   This should print `2.5.1+cu121 0.20.1+cu121 True`. **Why both at once:** Ultralytics needs
   torchvision. If torchvision is missing, pip fetches the newest one from PyPI, and that one
   requires a newer torch, so pip replaces your CUDA torch with a **CPU-only** build without
   asking. `python scripts/check_env.py` and `train_detector.py` now warn about this.
   **From Step 5 on, add `-c constraints\torch-cu121.txt` to every `pip install` on the PC.** It
   forbids pip from changing torch or torchvision; pip stops with an error instead (D032).
7. **Every new PowerShell window:** `cd C:\fyp\plastisight` then `.\.venv\Scripts\Activate.ps1`.

### Fix: CUDA not available

If `check_env.py` warns "An NVIDIA GPU is present but PyTorch ... cannot use it", or
`torch.cuda.is_available()` prints `False`:

```powershell
pip uninstall -y torch torchvision
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expect `2.5.1+cu121 True`. Installing the project afterwards (`pip install -e ".[dev,ml]"`) keeps
this build, because the installed versions already satisfy every requirement.

### Windows notes

- **Data loading workers.** Windows starts worker processes more slowly than Linux, and too many
  workers can use up the 16 GB of RAM. `num_workers` in `configs/base.yaml` is set to 2 for this
  reason; try 4 if training looks CPU-bound (GPU use in `nvidia-smi` stays low).
- **Script entry points.** On Windows each worker process re-imports the script, so every script
  in `scripts/` keeps its code inside `if __name__ == "__main__":`. A unit test checks this.
- **Paths.** The code uses `pathlib` everywhere, so `data/taco` works on Windows. In configs and
  command-line overrides, write Windows paths with forward slashes, for example
  `paths.data_dir=D:/plastisight-data`; backslashes also work but are easier to get wrong.
- **OCR.** EasyOCR goes into the main `.venv` (with the constraints file). PaddleOCR goes into its
  own `.venv-paddle`, because it brings its own OpenCV. See [text.md](text.md).
- **WSL2 (optional).** If something Linux-only ever blocks you, WSL2 with Ubuntu is still a
  fallback; the repo and configs work unchanged there.

## 2. MacBook M3

```bash
brew install python@3.11 git
git clone https://github.com/kus4l/plastisight.git
cd plastisight
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision          # includes Apple GPU (MPS) support
pip install -e ".[dev,ml,app]"
```

The Mac has 8 GB shared between the CPU and GPU and 256 GB of disk, so keep only small data
subsets (the dev set) on it, not the full TACO or LogoDet-3K folders.

## 3. Google Colab (backup)

```python
!git clone https://github.com/kus4l/plastisight.git
%cd plastisight
!pip install -e ".[ml]"
```

Colab already includes PyTorch with CUDA. Store datasets in Google Drive and point
`paths.data_dir` at them with an override, for example `paths.data_dir=/content/drive/MyDrive/plastisight-data`.
Free sessions disconnect, so save checkpoints to Drive.

## 4. Check the setup (any machine)

```bash
pytest
python scripts/check_env.py
```

`check_env.py` prints the OS, Python, GPU, which device `device: auto` would use, the git commit
and installed library versions. It does not write to the experiment log.

## Optional extras

| Extra | Installs | When |
|---|---|---|
| `dev` | pytest, ruff | everywhere |
| `ml` | ultralytics, timm, pytorch-metric-learning, faiss-cpu, albumentations, scikit-learn, opencv | training / inference machines |
| `ocr-easy` | EasyOCR | Step 5, main environment, with `-c constraints\torch-cu121.txt` |
| `ocr-paddle` | PaddleOCR + PaddlePaddle (CPU) | Step 5 comparison, separate `.venv-paddle` only |
| `app` | FastAPI, SQLAlchemy, Jinja2, uvicorn | dashboard (Step 10) |

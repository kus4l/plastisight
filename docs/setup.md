# Setup

PlastiSight runs on three machines. Use the same repository and configs on all of them.

| Machine | Use it for |
|---|---|
| Windows 10 PC, RTX 2060 6 GB, 16 GB RAM (WSL2 Ubuntu) | Training the detector and logo model, full evaluation runs |
| MacBook M3, 8 GB | Writing code, running tests, the dashboard, small inference checks |
| Google Colab (free) | Backup only, for runs that do not fit in 6 GB of VRAM |

## 1. Windows PC: WSL2 with GPU

1. Check your Windows version: press `Win+R`, type `winver`. GPU support in WSL2 needs
   Windows 10 **21H2 or newer** (build 19044+). Update Windows if it is older.
2. Install or update the normal **NVIDIA Game Ready or Studio driver for Windows**. Do not install
   any NVIDIA driver inside Ubuntu; WSL2 uses the Windows driver.
3. In PowerShell (as Administrator):
   ```powershell
   wsl --install -d Ubuntu-22.04
   wsl --update
   ```
   Restart if asked, then open "Ubuntu 22.04" from the Start menu and create a user.
4. Inside Ubuntu, check the GPU is visible:
   ```bash
   nvidia-smi
   ```
   You should see the RTX 2060. If not, update the Windows driver and run `wsl --update` again.
5. Install Python 3.11 and git:
   ```bash
   sudo apt update
   sudo apt install -y software-properties-common git
   sudo add-apt-repository -y ppa:deadsnakes/ppa
   sudo apt install -y python3.11 python3.11-venv python3.11-dev
   ```
6. Clone **inside the Linux filesystem** (not under `/mnt/c/`), because reading many images from
   the Windows drive through WSL is much slower:
   ```bash
   cd ~
   git clone https://github.com/kus4l/plastisight.git
   cd plastisight
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   ```
7. Install PyTorch with CUDA. Go to https://pytorch.org/get-started/locally/, choose
   *Stable · Linux · Pip · Python · CUDA 12.x*, and run the command it shows. Then:
   ```bash
   pip install -e ".[dev,ml]"
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   This should print `True NVIDIA GeForce RTX 2060`.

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
| `ml` | ultralytics, timm, pytorch-metric-learning, faiss-cpu, albumentations, scikit-learn, opencv, rapidfuzz | training / inference machines |
| `ocr-easy`, `ocr-paddle` | EasyOCR / PaddleOCR | Step 5 (we compare both, then keep one) |
| `app` | FastAPI, SQLAlchemy, Jinja2, uvicorn | dashboard (Step 10) |

# Setup

## 1. Creating venv

### Windows

```bash
python -m venv venv
```

### Linux / macOS

```bash
python3 -m venv venv
```


## 2. Activating venv

### Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

### Windows CMD

```cmd
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## 3. Installing dependencies

Python 3.11. A venv stores absolute paths, so create a new one on every machine (and after moving
the folder) instead of copying it.

**Windows with an NVIDIA GPU** - install the CUDA build of PyTorch first (on Windows, PyPI only has
the CPU build):

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

**All machines:**

```bash
pip install -r requirements.txt
```

This also installs the [KST library](https://github.com/milansegedinac/kst) (`learning_spaces`).
For tests and `report.ipynb`:

```bash
pip install -r requirements-dev.txt
```

## 4. Installing the project package (editable mode)

```bash
pip install -e .
```

## 5. Checking the setup

```bash
python -m pytest
python -c "import torch; print(torch.cuda.is_available())"
```

# Training

Run from the project root. Datasets (`data/*.npz`) are not in git; the same command and seed
recreate the same dataset.

```bash
# dataset with 50-1600 students per test
python scripts/generate_dataset.py --num-samples 80000 --min-items 2 --max-items 10 --size 50 100 200 400 800 1600 --weighted

# training, without and with the number of students as an input
python scripts/train.py --config configs/closure_set_encoder_daks_variable_n.toml --checkpoint-dir checkpoints/10items_closure_set_encoder_daks_variable_n
python scripts/train.py --config configs/closure_set_encoder_daks_variable_n_student_count.toml --checkpoint-dir checkpoints/10items_closure_set_encoder_daks_variable_n_student_count
```

Always pass `--checkpoint-dir`: without it every run writes to `checkpoints/best.pt`.

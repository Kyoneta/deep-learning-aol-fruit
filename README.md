# Fruit Image Autoencoder (Deep Learning AOL)

Convolutional Autoencoder (CAE) and comparative autoencoder study on a 3-class fresh fruit image dataset (`freshapples`, `freshbanana`, `freshoranges`).

## 1. Environment Setup (Python 3.12.4)

This project is pinned to **Python 3.12.4** and **TensorFlow 2.19.1** to match CI (`ubuntu-24.04`) and prevent local dependency conflicts. We recommend managing the environment with `uv`.

### Install `uv` (one-time)
* **Windows (PowerShell):**
  ```powershell
  winget install --id=astral-sh.uv -e
  ```
  *(Restart your terminal after installation.)*
* **macOS / Linux:**
  ```bash
  curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
  ```

### Create `.venv` and Install Dependencies
```bash
uv venv .venv --python 3.12.4 --seed
```

Activate the virtual environment:
* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
* **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install packages (includes `ruff` and `pytest`):
```bash
uv pip install -r requirements-dev.txt
```

In VS Code, press `Ctrl + Shift + P`, select **Python: Select Interpreter**, and point it to `.venv`.

## 2. Dataset Configuration

Raw images are excluded from Git. Place the three class folders directly inside `data/`:

```text
data/
├── freshapples/
├── freshbanana/
└── freshoranges/
```

Alternatively, keep the dataset outside the repository and override the path using the `FRUIT_DATASET_PATH` environment variable:

* **Windows (PowerShell):**
  ```powershell
  $env:FRUIT_DATASET_PATH="D:\path\to\dataset"
  ```
* **macOS / Linux:**
  ```bash
  export FRUIT_DATASET_PATH="/path/to/dataset"
  ```

## 3. Running EDA & Preprocessing

```bash
python run_eda_preprocessing.py
```

This script validates all images, prints summary statistics, and saves EDA metadata and visual verification grids into `outputs/` (ignored by Git).

## 4. Data & Preprocessing Contract (Handoff Notes)

Modules for data augmentation, CAE, and the second autoencoder variant should consume the standardized output from `src/preprocessing.py` (check `run_eda_preprocessing.py` for the exact function call).

| Specification | Value / Detail |
| :--- | :--- |
| **Total Valid Images** | 656 (`freshapples`: 232, `freshbanana`: 218, `freshoranges`: 206), 0 corrupted |
| **Raw Format** | 100% `RGBA` `.png` (composited onto a white background before RGB conversion) |
| **Output Image Tensor** | Shape `(656, 64, 64, 3)`, dtype `float32`, normalized to `[0.0, 1.0]` |
| **Output Labels** | Integer class indices for 3 classes (`shape: (656,)`) |
| **Resize Policy** | Direct resize to `64 x 64` (divisible by 16 for 4x stride-2 downsampling) |

### Key Insights for Downstream Tasks
* **Why `64 x 64` direct resize is kept:** Although 22.7% of raw images have aspect ratios outside `[0.75, 1.33]`, the dataset mixes white backgrounds with solid colored and textured backgrounds (wood, burlap, dark backdrops). Letterbox padding introduces artificial borders on non-white images, whereas direct resizing preserves shape and texture cleanly at `64 x 64`.
* **Small sample size (overfitting risk):** With only 656 images total and long training schedules (300+ epochs), training splits will overfit quickly without proper data augmentation.
* **Background complexity:** Expect slightly blurrier reconstructions on the minority of images containing complex backgrounds compared to clean white-background samples.

## 5. Development & Git Workflow

Do not push directly to `main`. Always work on a dedicated feature branch and open a Pull Request.

Before pushing, run the exact same checks enforced by GitHub Actions CI:

```bash
ruff check .
python -m pytest -v
```

### Branch Naming Convention
* `feat/augmentation-pipeline`
* `feat/cae-model`
* `feat/vae-model` (or chosen second architecture)
* `docs/<topic>`
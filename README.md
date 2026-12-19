# Fruit Image Autoencoder (Deep Learning AOL)

Convolutional Autoencoder (CAE) and comparative autoencoder study on a 3-class fresh fruit image dataset (`freshapples`, `freshbanana`, `freshoranges`).

## 1. Environment Setup (Python 3.12.4)

This project is pinned to **Python 3.12.4** and **TensorFlow 2.19.1** to match CI (`ubuntu-24.04`) and prevent local dependency conflicts. We manage the environment with `uv`.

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
```powershell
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

Install packages (includes `ipykernel` and `ruff`):
```powershell
uv pip install -r requirements-dev.txt
```

### VS Code Jupyter Kernel Setup
1. Open any `.ipynb` file inside `notebooks/`.
2. Click **Select Kernel** in the top-right corner of VS Code.
3. Choose **Python Environments**, then select `.venv` (**Python 3.12.4**). Do not use global Python.

## 2. Dataset Configuration

Raw images are excluded from Git via `.gitignore` and must never be committed or included in the final `.zip` submission. Place the three class folders directly inside `data/`:

```text
data/
├── freshapples/
├── freshbanana/
└── freshoranges/
```

Each notebook declares `PATH = "data"` in its top configuration cell and automatically resolves `../data` when run from inside `notebooks/`. Change `PATH` at the top of the notebook if your local dataset lives elsewhere.

## 3. Repository & Notebook Structure

Development is split into standalone notebooks inside `notebooks/` to avoid Git merge conflicts on `.ipynb` JSON files:

```text
notebooks/
├── 01_eda_preprocessing.ipynb   # Part 1: EDA & Preprocessing
├── 02_augmentation_split.ipynb  # Part 2: Data Augmentation & Stratified Split
├── 03_cae_model.ipynb           # Part 3: Convolutional Autoencoder (Model 1)
├── 04_second_model.ipynb        # Part 4: Second Autoencoder Architecture (Model 2)
├── 05_reconstruction_viz.ipynb  # Part 5: Original vs Reconstructed Comparison
└── 06_latent_comparison.ipynb   # Part 6: Latent Space Visualization & Evaluation
```

Before final submission, cells from all notebooks will be merged into a single standalone `.ipynb` file with all outputs preserved.

## 4. Data & Preprocessing Contract (Handoff Notes)

Downstream notebooks (`02` through `06`) must follow the tensor contract produced by `notebooks/01_eda_preprocessing.ipynb`:

| Specification | Value / Detail |
| :--- | :--- |
| **Total Valid Images** | 656 (`freshapples`: 232, `freshbanana`: 218, `freshoranges`: 206), 0 corrupted |
| **Raw Format** | 100% `RGBA` `.png` converted to `RGB` |
| **Config Variables** | `PATH = "data"`, `IMG_SIZE = 64`, `SEED = 42` |
| **Output Image Tensor (`X`)** | Shape `(656, 64, 64, 3)`, dtype `float32`, normalized to `[0.0, 1.0]` |
| **Output Labels (`y`)** | Integer class indices (`shape: (656,)`, dtype `int32`) with `class_names` sorted alphabetically |
| **Resize Policy** | Direct resize to `64 x 64` (divisible by 16 for 4x stride-2 downsampling) |

### Key Insights for Downstream Tasks
* **Why `64 x 64` direct resize is kept:** Although 22.7% of raw images have aspect ratios outside `[0.75, 1.33]`, the dataset mixes white backgrounds with solid colored and textured backgrounds (wood, burlap, dark backdrops). Letterbox padding introduces artificial borders on non-white images, whereas direct resizing preserves shape and texture cleanly at `64 x 64`.
* **Small sample size (overfitting risk):** With only 656 images total and long training schedules (300+ epochs), training splits will overfit quickly without proper data augmentation.
* **Background complexity:** Expect slightly blurrier reconstructions on the minority of images containing complex backgrounds compared to clean white-background samples.

## 5. Development & Git Workflow

Do not push directly to `main`. Always work on a dedicated feature branch and open a Pull Request.

1. Click **Clear All Outputs** in VS Code before committing `.ipynb` files during development so Pull Request diffs stay readable.
2. Run the same Ruff linter enforced by GitHub Actions CI before pushing:

```powershell
ruff check .
```

### Branch Naming Convention
* `feat/notebook-augmentation-split`
* `feat/notebook-cae-model`
* `feat/notebook-second-model`
* `feat/notebook-reconstruction-viz`
* `feat/notebook-latent-comparison`
* `docs/<topic>`
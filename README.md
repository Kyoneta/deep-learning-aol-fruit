# Fruit Image Autoencoder (Deep Learning AOL)

Comparative study of a **Convolutional Autoencoder (CAE)** and a **Variational Autoencoder (VAE)** trained on a 3-class fresh fruit image dataset (`freshapples`, `freshbanana`, `freshoranges`). Both models compress `64 x 64 x 3` RGB images into a 128-dimensional latent space and are evaluated on reconstruction fidelity (MSE, PSNR, SSIM) and latent manifold structure (PCA, t-SNE, Silhouette Score, and cross-class interpolation).

## 1. Environment Setup (Python 3.12.4)

This project is pinned to **Python 3.12.4** and **TensorFlow 2.19.1** to match GitHub Actions CI (`ubuntu-24.04`) and avoid local dependency drift. The environment is managed with `uv`.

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

Install packages (includes `ipykernel`, `nbformat`, and `ruff`):
```powershell
uv pip install -r requirements-dev.txt
```

### VS Code Jupyter Kernel Setup
1. Open any `.ipynb` file inside `notebooks/`.
2. Click **Select Kernel** in the top-right corner of VS Code.
3. Choose **Python Environments**, then select `.venv` (**Python 3.12.4**). Do not use global Python.

## 2. Dataset Configuration & Submission Exclusions

Raw images (`data/`) and large binary artifacts (`*.weights.h5`, `*.npz`) are excluded via `.gitignore` and must never be committed to Git or bundled inside the final submission `.zip`. Place the three class folders directly inside `data/`:

```text
data/
├── freshapples/
├── freshbanana/
└── freshoranges/
```

Every notebook declares `PATH = "data"` in its top configuration cell and automatically resolves `../data` when executed from inside `notebooks/`. Update `PATH` at the top of the notebook if your local dataset lives elsewhere.

## 3. Repository & Notebook Structure

Development is modularized across standalone notebooks (`01` through `07`) to prevent `.ipynb` merge conflicts, then consolidated into one reproducible final submission notebook (`notebooks/fruit_autoencoder_aol_final.ipynb`):

```text
.
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb               # Part 1: EDA & Preprocessing Contract
│   ├── 02_augmentation_split.ipynb              # Part 2: On-the-Fly Augmentation & 80:20 Stratified Split
│   ├── 03_cae_model.ipynb                       # Part 3: Convolutional Autoencoder (1.86M params)
│   ├── 04_vae_model.ipynb                       # Part 4: Variational Autoencoder (4.64M params, KL warmup ready)
│   ├── 05_training_comparison_cae_vae.ipynb     # Part 5: 300-Epoch Training, Checkpointing & Loss Curves
│   ├── 06_reconstruction_viz.ipynb              # Part 6: Original vs. Reconstructed Grid & Pixel Error Maps
│   ├── 07_latent_space_visual.ipynb             # Part 7: PCA/t-SNE Projections, Silhouette & Interpolation
│   ├── fruit_autoencoder_aol_final.ipynb        # Final Unified Submission Notebook (Parts 1 to 8, outputs saved)
│   └── experiment_runs/                         # Saved JSON metrics and CSV training histories (.weights.h5/.npz ignored)
└── requirements-dev.txt
```

### Execution Guide
* **Running the unified final notebook (recommended):** Open `notebooks/fruit_autoencoder_aol_final.ipynb` with the `.venv` kernel and click **Run All**. By default, `FORCE_RETRAIN = False`: if 300-epoch weights and history files already exist in `notebooks/experiment_runs/`, cached artifacts are loaded immediately. On a clean machine without weight files, both models train automatically for 300 epochs from scratch.
* **Running modular notebooks individually:** Run `notebooks/05_training_comparison_cae_vae.ipynb` first to generate `cae_best.weights.h5` and `vae_best.weights.h5` inside `notebooks/experiment_runs/`. Both `06_reconstruction_viz.ipynb` and `07_latent_space_visual.ipynb` depend on those saved checkpoints.

## 4. Data & Preprocessing Contract

All modeling and evaluation notebooks follow the deterministic tensor contract established in Part 1 and Part 2:

| Specification | Value / Detail |
| :--- | :--- |
| **Total Valid Images** | 656 (`freshapples`: 232, `freshbanana`: 218, `freshoranges`: 206), 0 corrupted |
| **Raw Format** | 100% `RGBA` `.png` converted to `RGB` |
| **Config Variables** | `PATH = "data"`, `IMG_SIZE = 64`, `SEED = 42`, `BATCH_SIZE = 32`, `LATENT_DIM = 128` |
| **Output Image Tensor (`X`)** | Shape `(656, 64, 64, 3)`, dtype `float32`, normalized to `[0.0, 1.0]` |
| **Output Labels (`y`)** | Integer class indices (`shape: (656,)`, dtype `int32`), `class_names` sorted alphabetically |
| **Resize Policy** | Direct resize to `64 x 64` (divisible by 16 for 4x stride-2 downsampling) |
| **Data Split** | 80:20 stratified (`524` train pool, `132` held-out test); training uses an internal 80:20 validation carve-out (`419` train, `105` validation) with zero pixel-level leakage |

### Key Dataset Notes
* **Why `64 x 64` direct resize is kept:** Although 22.7% of raw images have aspect ratios outside `[0.75, 1.33]`, the dataset mixes white backgrounds with solid colored and textured backdrops. Letterbox padding introduces artificial borders on non-white images, whereas direct resizing preserves object shape and surface texture cleanly.
* **Augmentation for small sample size:** With 656 total images across 300 epochs, training batches apply on-the-fly horizontal flip, mild rotation (`+/-18` degrees), zoom (`0.1`), and brightness shift (`+/-0.1`) identically to both input and target images.

## 5. Final Experimental Results (300 Epochs, Held-Out Test Set `N = 132`)

Both models were trained for 300 epochs with Adam (`lr = 1e-3`). To prevent posterior collapse, the VAE uses an **80-epoch linear KL warmup** (`kl_weight` ramped from `0.0` to `1.0`), post-warmup checkpoint selection on `val_loss`, log-variance clipping (`[-10.0, 10.0]`), and deterministic `z_mean` decoding during evaluation (`training=False`).

| Evaluation Metric | CAE (Convolutional Autoencoder) | VAE (80-Epoch KL Warmup) |
| :--- | :---: | :---: |
| **Trainable Parameters** | 1,857,955 | 4,637,187 |
| **Best Checkpoint Epoch** | 260 | 290 |
| **Test MSE (Lower is better)** | `0.0068` (`std = 0.0042`) | `0.0110` (`std = 0.0062`) |
| **Test PSNR dB (Higher is better)** | `22.3192` (`std = 2.3311`) | `20.2159` (`std = 2.3020`) |
| **Test SSIM (Higher is better)** | `0.6924` (`std = 0.1197`) | `0.6092` (`std = 0.1259`) |
| **Latent Mean / Std (128D)** | `-0.5972` / `10.5334` | `-0.0045` / `0.5272` |
| **Latent Range (128D)** | `[-53.52, 46.51]` | `[-4.00, 3.91]` |
| **PCA 2D Explained Variance** | `22.00%` | `22.46%` |
| **Silhouette (128D / PCA 2D / t-SNE 2D)** | `0.0750` / `0.2635` / `0.3070` | `0.0598` / `0.0315` / `0.0343` |

### Per-Class Test Performance

| Fruit Class (`N`) | CAE MSE | CAE SSIM | VAE MSE | VAE SSIM |
| :--- | :---: | :---: | :---: | :---: |
| `freshapples` (`47`) | `0.006079` | `0.703646` | `0.009830` | `0.614193` |
| `freshbanana` (`44`) | `0.007861` | `0.661784` | `0.011861` | `0.584378` |
| `freshoranges` (`41`) | `0.006537` | `0.712393` | `0.011293` | `0.630219` |

### Summary Trade-Off
* **CAE** delivers sharper pixel reconstructions across all three fruit classes (38% lower MSE, `+2.10 dB` PSNR, `+0.083` SSIM) and stronger 2D class separability (`t-SNE Silhouette = 0.3070`) because its loss optimizes reconstruction error without a prior constraint.
* **VAE** regularizes the 128D latent space roughly 20x tighter around zero (`std = 0.5272` vs. `10.5334`), producing a compact, continuous manifold better suited for generative sampling and smooth cross-class interpolation at the cost of softer reconstructions.

## 6. Development & Git Workflow

Do not push directly to `main`. Work on a dedicated feature or docs branch and open a Pull Request.

1. During active development on modular notebooks, clear outputs when possible so Pull Request diffs stay readable. For the finalized submission notebook (`notebooks/fruit_autoencoder_aol_final.ipynb`), keep all executed outputs and plots saved.
2. Run the same Ruff linter enforced by GitHub Actions CI before pushing:
   ```powershell
   ruff check .
   ```
"""Build a single clean, Ruff-compliant final submission notebook from notebooks 01-07."""

import re
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(".")
NB_DIR = ROOT / "notebooks"
OUT_NB = NB_DIR / "fruit_autoencoder_aol_final.ipynb"


def load_nb(filename: str):
    return nbf.read(NB_DIR / filename, as_version=4)


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code_cell(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_part1_cells():
    nb01 = load_nb("01_eda_preprocessing.ipynb")
    cells = [nbf.v4.new_markdown_cell(c.source) if c.cell_type == "markdown" else nbf.v4.new_code_cell(c.source) for c in nb01.cells]

    # Inject unified imports and global experiment hyperparameters into Cell 2
    orig_lines = cells[2].source.splitlines()
    import_lines = []
    body_lines = []
    in_imports = True
    for line in orig_lines:
        stripped = line.strip()
        if in_imports and (stripped.startswith(("import ", "from ")) or stripped == ""):
            if stripped:
                import_lines.append(stripped)
        else:
            in_imports = False
            body_lines.append(line)

    merged_imports = [
        "import csv",
        "import json",
        "from collections import Counter",
        "from pathlib import Path",
        "from time import perf_counter",
        "",
        "import matplotlib.pyplot as plt",
        "import numpy as np",
        "import pandas as pd",
        "import tensorflow as tf",
        "from PIL import Image, UnidentifiedImageError",
        "from sklearn.decomposition import PCA",
        "from sklearn.manifold import TSNE",
        "from sklearn.metrics import silhouette_score",
        "from sklearn.model_selection import train_test_split",
        "from tensorflow.keras import Model, layers",
    ]

    extra_config = [
        "",
        "# Shared Training & Evaluation Configuration",
        "BATCH_SIZE = 32",
        "LATENT_DIM = 128",
        "EPOCHS = 300",
        "LEARNING_RATE = 1e-3",
        "KL_WARMUP_EPOCHS = 80",
        "FORCE_RETRAIN = False  # Set True to retrain both models from scratch",
    ]

    cells[2].source = "\n".join(merged_imports) + "\n\n" + "\n".join(body_lines).strip() + "\n" + "\n".join(extra_config)
    return cells


def translate_part2_code(source: str) -> str:
    replacements = [
        (
            "# Pastikan tidak ada gambar dengan piksel identik di kedua subset.",
            "# Ensure no images with identical pixels appear in both subsets.",
        ),
        ('"Latih"', '"Train"'),
        ('"Uji"', '"Test"'),
        ('ylabel="Jumlah gambar"', 'ylabel="Number of images"'),
        (
            'print("Batch latih", len(train_ds), "  Batch uji", len(test_ds))',
            'print("Train batches:", len(train_ds), " | Test batches:", len(test_ds))',
        ),
        ('name + " \u00b7 asli"', 'f"{name} (original)"'),
        ('f"Variasi {col}"', 'f"Variant {col}"'),
    ]
    for old, new in replacements:
        source = source.replace(old, new)
    return source


def build_part2_cells():
    nb02 = load_nb("02_augmentation_split.ipynb")
    cells = [
        md_cell(
            """
            ---
            # Part 2: Data Augmentation and Stratified Train/Test Split

            This section defines the on-the-fly augmentation pipeline and performs a deterministic 80:20 stratified split on the 656 preprocessed fruit images (`524` train, `132` test) so both CAE and VAE are evaluated on the exact same held-out images.
            """
        ),
        md_cell(
            """
            ### 2.1 Augmentation Design

            Transformations are defined upfront and applied dynamically only to training batches so augmented copies never leak into the test set.

            | Transformation | Setting | Rationale |
            | --- | --- | --- |
            | Horizontal Flip | Left and right | Changes object orientation without altering fruit class. |
            | Rotation | +/-18 degrees (`0.05` turns) | Simulates mild camera tilt. |
            | Zoom | Factor `0.1` | Introduces moderate object scale variation. |
            | Brightness | Up to +/-`0.1` on `[0, 1]` scale | Reflects lighting variation observed during EDA. |

            Rotation and zoom use nearest-pixel border filling, while brightness shifts are bounded to preserve color and texture cues.
            """
        ),
        code_cell(nb02.cells[4].source),
        md_cell(
            """
            ### 2.2 Stratified 80:20 Split

            Out of 656 preprocessed images, `stratify=y` allocates 524 images to training and 132 images to the held-out test set while preserving exact class ratios. Sharing `train_idx` and `test_idx` ensures fair model comparison.
            """
        ),
        code_cell(translate_part2_code(nb02.cells[6].source)),
        code_cell(translate_part2_code(nb02.cells[7].source)),
        md_cell(
            """
            All three classes are proportionally represented in both subsets (for example, `freshapples` splits into 185 training and 47 test images). Byte-level checks verify that zero identical preprocessed images cross the train/test boundary.

            ### 2.3 Autoencoder Input/Target Pipeline

            Because each augmented image must match its own reconstruction target (for example, a rotated banana must reconstruct to the same rotated orientation), augmentation is applied once per batch and returned as `(transformed, transformed)`. Test batches use clean unaugmented images.
            """
        ),
        code_cell(translate_part2_code(nb02.cells[9].source)),
        md_cell(
            """
            ### 2.4 Augmentation Preview

            A separate seeded augmentation instance is used for visualization so previewing samples does not advance the training generator state.
            """
        ),
        code_cell(translate_part2_code(nb02.cells[11].source)),
        md_cell(
            """
            The first column shows the original preprocessed training image, followed by four stochastic augmented variants. Every epoch processes all 524 training images across 17 batches (`BATCH_SIZE = 32`).
            """
        ),
    ]
    return cells


def extract_clean_body(source: str) -> str:
    kept = []
    for line in source.splitlines():
        s = line.strip()
        if s.endswith(".summary()") or s.startswith("print("):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def build_part3_cells():
    nb03 = load_nb("03_cae_model.ipynb")
    enc_src = extract_clean_body(nb03.cells[3].source)
    dec_src = extract_clean_body(nb03.cells[5].source)
    full_src = extract_clean_body(nb03.cells[7].source)

    build_cae_code = (
        "def build_cae():\n"
        '    """Build the synchronized Convolutional Autoencoder (1,857,955 params)."""\n'
        + textwrap.indent(enc_src, "    ")
        + "\n\n"
        + textwrap.indent(dec_src, "    ")
        + "\n\n"
        + textwrap.indent(full_src, "    ")
        + "\n    return autoencoder\n\n\n"
        "autoencoder = build_cae()\n"
        'ae_encoder = autoencoder.get_layer("encoder")\n'
        'ae_decoder = autoencoder.get_layer("decoder")\n'
        "ae_encoder.summary()\n"
        "ae_decoder.summary()\n"
        "autoencoder.summary()"
    )

    sanity_code = """
    z_cae_preview = ae_encoder(sample_x, training=False)
    recon_cae_preview = autoencoder(sample_x, training=False)
    assert (
        z_cae_preview.shape == (len(sample_x), LATENT_DIM)
        and recon_cae_preview.shape == sample_x.shape
    )
    assert 0.0 <= tf.reduce_min(recon_cae_preview) <= tf.reduce_max(recon_cae_preview) <= 1.0
    print(
        f"Input {sample_x.shape} -> Latent {z_cae_preview.shape} "
        f"-> Output {recon_cae_preview.shape}"
    )
    print(
        f"Output range: [{tf.reduce_min(recon_cae_preview):.4f}, "
        f"{tf.reduce_max(recon_cae_preview):.4f}]"
    )
    """

    return [
        md_cell(
            """
            ---
            # Part 3: Convolutional Autoencoder (CAE) Architecture

            Model 1 is a deterministic Convolutional Autoencoder (`fruit_cae`) that compresses `64x64x3` fruit images into a 128-dimensional latent vector via four strided convolutional downsampling blocks and reconstructs them with `UpSampling2D` + `Conv2D` blocks to avoid checkerboard artifacts. The final RGB layer uses a sigmoid activation to match the `[0, 1]` pixel range.
            """
        ),
        code_cell(build_cae_code),
        md_cell(
            """
            ### 3.1 Pre-Training Forward Pass Sanity Check

            A single batch is passed through the untrained CAE with `training=False` to verify tensor shapes (`(32, 128)` latent, `(32, 64, 64, 3)` output) and sigmoid output bounds in `[0, 1]`.
            """
        ),
        code_cell(sanity_code),
        md_cell(
            """
            The CAE contains **1,857,955 parameters** (914,752 in the encoder and 943,203 in the decoder). Initial reconstructions cluster near `0.5` as expected from an untrained sigmoid output layer.
            """
        ),
    ]


def build_part4_cells():
    nb04 = load_nb("04_vae_model.ipynb")

    instantiation_code = """
    vae_encoder = build_encoder(IMG_SIZE, LATENT_DIM)
    vae_decoder = build_decoder(IMG_SIZE, LATENT_DIM)
    vae = VAE(vae_encoder, vae_decoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))

    # Build submodel weights on a single sample
    _ = vae(sample_x[:1], training=False)

    vae_encoder.summary()
    vae_decoder.summary()
    print(f"Total VAE parameters: {vae.count_params():,}")
    """

    sanity_code = """
    # Verify pre-training VAE shapes and deterministic z_mean reconstruction bounds
    test_images = sample_x
    z_mean_preview, z_log_var_preview, z_preview = vae_encoder(
        test_images, training=False
    )
    reconstructed_preview = vae_decoder(z_mean_preview, training=False)

    print("Input shape        :", test_images.shape)
    print("Latent vector shape:", z_preview.shape)
    print("Reconstructed shape:", reconstructed_preview.shape)
    print("Min pixel value    :", float(tf.reduce_min(reconstructed_preview).numpy()))
    print("Max pixel value    :", float(tf.reduce_max(reconstructed_preview).numpy()))
    """

    return [
        md_cell(
            """
            ---
            # Part 4: Variational Autoencoder (VAE) Architecture

            Model 2 is a Variational Autoencoder using the same `64x64x3` input and 128-dimensional latent bottleneck, extended with probabilistic latent parameters (`z_mean`, `z_log_var`), clipped log-variance (`[-10.0, 10.0]`) for numerical stability, the reparameterization trick during training, and deterministic `z_mean` decoding during evaluation (`training=False`).
            """
        ),
        md_cell("### 4.1 Reparameterization Sampling Layer"),
        code_cell(nb04.cells[4].source),
        md_cell("### 4.2 VAE Encoder"),
        code_cell(nb04.cells[6].source),
        md_cell("### 4.3 VAE Decoder"),
        code_cell(nb04.cells[8].source),
        md_cell("### 4.4 Custom VAE Model Class (KL Warmup Ready)"),
        code_cell(nb04.cells[10].source),
        code_cell(instantiation_code),
        md_cell(
            """
            ### 4.5 Pre-Training Forward Pass Sanity Check

            Verify latent tensor shapes and pixel bounds (`[0, 1]`) before training begins.
            """
        ),
        code_cell(sanity_code),
    ]


def build_part5_cells():
    setup_and_train_code = """
    def resolve_runs_dir():
        \"\"\"Locate existing 300-epoch weights/metrics or default to experiment_runs/.\"\"\"
        candidates = (Path("experiment_runs"), Path("notebooks/experiment_runs"))
        for candidate in candidates:
            if (
                (candidate / "cae_best.weights.h5").exists()
                and (candidate / "vae_best.weights.h5").exists()
            ):
                return candidate
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                return candidate
        return Path("experiment_runs")


    RUNS_DIR = resolve_runs_dir()

    # Deterministic 80:20 validation carve-out from train_idx (matches 05_training_comparison_cae_vae)
    train_sub_idx, val_idx = train_test_split(
        train_idx,
        test_size=0.2,
        stratify=y[train_idx],
        random_state=SEED,
    )
    train_sub_pixels = {im.tobytes() for im in X[train_sub_idx]}
    assert all(X[i].tobytes() not in train_sub_pixels for i in val_idx)
    print(
        f"Training split: {len(train_sub_idx)} train | "
        f"{len(val_idx)} val | {len(test_idx)} test | runs_dir={RUNS_DIR}"
    )


    def make_training_datasets(x, train_indices, val_indices):
        aug_layer = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal", seed=SEED),
                layers.RandomRotation(0.05, fill_mode="nearest", seed=SEED + 1),
                layers.RandomZoom(0.1, fill_mode="nearest", seed=SEED + 2),
                layers.RandomBrightness(0.1, value_range=(0.0, 1.0), seed=SEED + 3),
            ],
            name="fruit_augmentation",
        )

        def augmented_pair(batch):
            transformed = tf.clip_by_value(aug_layer(batch, training=True), 0.0, 1.0)
            return transformed, transformed

        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 2
        ds_train = (
            tf.data.Dataset.from_tensor_slices(x[train_indices])
            .shuffle(len(train_indices), seed=SEED)
            .batch(BATCH_SIZE)
            .map(augmented_pair)
            .with_options(opts)
            .prefetch(1)
        )
        ds_val = (
            tf.data.Dataset.from_tensor_slices((x[val_indices], x[val_indices]))
            .batch(BATCH_SIZE)
            .with_options(opts)
            .prefetch(1)
        )
        return ds_train, ds_val


    class KLWarmupCallback(tf.keras.callbacks.Callback):
        def __init__(self, warmup_epochs=KL_WARMUP_EPOCHS):
            super().__init__()
            self.warmup_epochs = warmup_epochs

        def on_epoch_begin(self, epoch, logs=None):
            weight = min(1.0, (epoch + 1) / float(self.warmup_epochs))
            self.model.kl_weight.assign(weight)

        def on_epoch_end(self, epoch, logs=None):
            if logs is not None:
                logs["kl_weight"] = float(self.model.kl_weight.numpy())


    class PostWarmupCheckpoint(tf.keras.callbacks.Callback):
        def __init__(self, filepath, monitor="val_loss", min_epoch=KL_WARMUP_EPOCHS):
            super().__init__()
            self.filepath = str(filepath)
            self.monitor = monitor
            self.min_epoch = min_epoch
            self.best = float("inf")
            self.best_epoch = None

        def on_epoch_end(self, epoch, logs=None):
            current_epoch = epoch + 1
            if current_epoch < self.min_epoch:
                return
            current = (logs or {}).get(self.monitor)
            if current is not None and np.isfinite(current) and current < self.best:
                self.best = float(current)
                self.best_epoch = current_epoch
                self.model.save_weights(self.filepath)


    def train_or_load_model(
        name,
        x,
        labels,
        classes,
        train_indices,
        val_indices,
        test_indices,
        epochs=EPOCHS,
        force_retrain=FORCE_RETRAIN,
    ):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        best = RUNS_DIR / f"{name}_best.weights.h5"
        hist_path = RUNS_DIR / f"{name}_history.csv"
        res_path = RUNS_DIR / f"{name}_results.json"

        if (
            not force_retrain
            and best.exists()
            and hist_path.exists()
            and res_path.exists()
        ):
            cached = json.loads(res_path.read_text(encoding="utf-8"))
            print(
                f"[CACHE] Loaded saved {cached['epochs']}-epoch artifacts for "
                f"{name.upper()} from {RUNS_DIR}"
            )
            return cached

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        ds_train, ds_val = make_training_datasets(x, train_indices, val_indices)
        logger = tf.keras.callbacks.CSVLogger(hist_path)

        if name == "cae":
            model = build_cae()
            model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="mse")
            recon_key = "loss"
            ckpt = tf.keras.callbacks.ModelCheckpoint(
                best,
                monitor="val_" + recon_key,
                save_best_only=True,
                save_weights_only=True,
                mode="min",
            )
            callbacks = [ckpt, logger]
        elif name == "vae":
            model = VAE(
                build_encoder(IMG_SIZE, LATENT_DIM),
                build_decoder(IMG_SIZE, LATENT_DIM),
                kl_weight=0.0,
            )
            model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE))
            model(x[train_indices[:1]], training=False)
            recon_key = "reconstruction_loss"
            warmup_cb = KLWarmupCallback(warmup_epochs=KL_WARMUP_EPOCHS)
            ckpt = PostWarmupCheckpoint(
                best,
                monitor="val_loss",
                min_epoch=min(KL_WARMUP_EPOCHS, epochs),
            )
            callbacks = [warmup_cb, ckpt, logger]
        else:
            raise ValueError(f"Unsupported model name: {name}")

        begin = perf_counter()
        history = model.fit(
            ds_train,
            validation_data=ds_val,
            epochs=epochs,
            verbose=2,
            callbacks=callbacks,
            shuffle=False,
        ).history
        seconds = perf_counter() - begin

        if name == "vae" and ckpt.best_epoch is None:
            model.save_weights(best)
            used = len(history["val_" + recon_key]) - 1
        elif name == "vae":
            used = ckpt.best_epoch - 1
        else:
            used = int(np.argmin(history["val_" + recon_key]))

        model.load_weights(best)
        expected = x[test_indices]
        predicted = model.predict(expected, batch_size=BATCH_SIZE, verbose=0)
        assert predicted.shape == expected.shape and np.isfinite(predicted).all()

        mse = np.mean(np.square(expected - predicted), axis=(1, 2, 3))
        ssim = tf.image.ssim(expected, predicted, max_val=1.0).numpy()
        scale = IMG_SIZE * IMG_SIZE * 3 if name == "vae" else 1

        result = {
            "model": name,
            "tf": tf.__version__,
            "epochs": epochs,
            "learning_rate": LEARNING_RATE,
            "parameters": model.count_params(),
            "best_epoch": used + 1,
            "validation_mse": history["val_" + recon_key][used] / scale,
            "final_validation_mse": history["val_" + recon_key][-1] / scale,
            "mse": float(mse.mean()),
            "ssim": float(ssim.mean()),
            "seconds": seconds,
            "class_results": {
                key: {
                    "n": int(np.sum(labels[test_indices] == i)),
                    "mse": float(mse[labels[test_indices] == i].mean()),
                    "ssim": float(ssim[labels[test_indices] == i].mean()),
                }
                for i, key in enumerate(classes)
            },
        }
        if name == "vae":
            result["kl_warmup_epochs"] = KL_WARMUP_EPOCHS
            result["checkpoint_monitor"] = "val_loss (post-warmup)"

        res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez_compressed(
            RUNS_DIR / f"{name}_test.npz",
            test=test_indices,
            labels=labels[test_indices],
            mse=mse,
            ssim=ssim,
        )
        return result
    """

    run_and_plot_code = """
    results = {
        name: train_or_load_model(
            name, X, y, class_names, train_sub_idx, val_idx, test_idx
        )
        for name in ("cae", "vae")
    }

    for name, row in results.items():
        print(
            f"{name.upper()} | params={row['parameters']:,} | "
            f"best_epoch={row['best_epoch']} | MSE={row['mse']:.6f} | "
            f"SSIM={row['ssim']:.6f}"
        )
        for key, group in row["class_results"].items():
            print(
                f"  {key}: n={group['n']}, "
                f"MSE={group['mse']:.6f}, SSIM={group['ssim']:.6f}"
            )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for axis, name in zip(axes, ("cae", "vae")):
        with (RUNS_DIR / f"{name}_history.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        column, scale = (
            ("loss", 1) if name == "cae" else ("reconstruction_loss", IMG_SIZE * IMG_SIZE * 3)
        )
        steps = [int(r["epoch"]) + 1 for r in rows]
        for key, label in [(column, "Train"), ("val_" + column, "Validation")]:
            axis.plot(steps, [float(r[key]) / scale for r in rows], label=label)
        axis.set(title=f"{name.upper()} Reconstruction MSE", xlabel="Epoch", yscale="log")
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[0].set_ylabel("Reconstruction MSE")
    plt.show()
    """

    reload_models_code = """
    # Load the trained 300-epoch best checkpoints into clean model instances for Parts 6 and 7
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    X_test_f32 = np.asarray(X_test, dtype=np.float32)
    y_test_int = np.asarray(y_test, dtype=int)

    autoencoder = build_cae()
    vae = VAE(
        build_encoder(IMG_SIZE, LATENT_DIM),
        build_decoder(IMG_SIZE, LATENT_DIM),
        kl_weight=1.0,
    )
    _ = vae(X_test_f32[:1], training=False)

    CAE_WEIGHTS = RUNS_DIR / "cae_best.weights.h5"
    VAE_WEIGHTS = RUNS_DIR / "vae_best.weights.h5"
    autoencoder.load_weights(CAE_WEIGHTS)
    vae.load_weights(VAE_WEIGHTS)

    ae_encoder = autoencoder.get_layer("encoder")
    ae_decoder = autoencoder.get_layer("decoder")
    vae_encoder = vae.encoder
    vae_decoder = vae.decoder

    print(f"[OK] Loaded CAE weights: {CAE_WEIGHTS}")
    print(f"[OK] Loaded VAE weights: {VAE_WEIGHTS}")
    """

    return [
        md_cell(
            """
            ---
            # Part 5: Model Training, Checkpointing, and Loss Curves (CAE vs. VAE)

            Both models are trained for **300 epochs** using Adam (`lr = 1e-3`) on the same stratified training subset (`419` train, `105` validation, `132` held-out test). The VAE uses an **80-epoch linear KL warmup** (`kl_weight` ramped from `0.0` to `1.0`) with post-warmup checkpointing (`val_loss`) to prevent posterior collapse.

            If saved 300-epoch weights and history files already exist in `RUNS_DIR` and `FORCE_RETRAIN = False`, cached artifacts are loaded directly; on a clean environment without weight files, both models are trained automatically from scratch.
            """
        ),
        code_cell(setup_and_train_code),
        code_cell(run_and_plot_code),
        code_cell(reload_models_code),
    ]


def build_part6_cells():
    nb06 = load_nb("06_reconstruction_viz.ipynb")
    cells = [
        md_cell(
            """
            ---
            # Part 6: Original vs. Reconstructed Image Visualization (CAE vs. VAE)

            This section evaluates the trained 300-epoch CAE and VAE on all 132 held-out test images using **MSE**, **PSNR**, and **SSIM**, displays 10 class-balanced reconstruction comparisons, and inspects per-class close-ups with absolute pixel error maps.
            """
        )
    ]

    for idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        c = nb06.cells[idx]
        src = c.source
        if idx == 4:
            src = src.replace(
                "# Lock TensorFlow seed so stochastic VAE sampling is reproducible.",
                "# Lock TensorFlow seed for reproducible evaluation (VAE decodes deterministic z_mean).",
            )
        if c.cell_type == "markdown":
            cells.append(nbf.v4.new_markdown_cell(src))
        else:
            cells.append(nbf.v4.new_code_cell(src))
    return cells


def build_part7_cells():
    nb07 = load_nb("07_latent_space_visual.ipynb")
    cells = [
        md_cell(
            """
            ---
            # Part 7: Latent Space Visualization and Interpolation (CAE vs. VAE)

            This section compares the learned 128-dimensional latent manifolds of the trained CAE and VAE (`z_mean`) on the 132 held-out test images via distribution statistics, Silhouette Scores, 2D PCA/t-SNE projections, and deterministic cross-class latent interpolation (`freshbanana` to `freshapples`).
            """
        )
    ]

    for idx in (3, 4, 5, 6, 7):
        c = nb07.cells[idx]
        if c.cell_type == "markdown":
            cells.append(nbf.v4.new_markdown_cell(c.source))
        else:
            cells.append(nbf.v4.new_code_cell(c.source))
    return cells


def build_part8_summary_cell():
    return [
        md_cell(
            """
            ---
            # Part 8: Final Model Comparison Summary (CAE vs. VAE)

            | Evaluation Dimension | CAE (Convolutional Autoencoder) | VAE (Variational Autoencoder, 80-Epoch KL Warmup) |
            | --- | --- | --- |
            | **Trainable Parameters** | 1,857,955 | 4,637,187 |
            | **Training Schedule** | 300 epochs, Adam (`1e-3`), MSE loss (best epoch 260) | 300 epochs, Adam (`1e-3`), 80-epoch KL warmup (best epoch 290) |
            | **Test MSE (Lower is better)** | `0.0068` (`std = 0.0042`) | `0.0110` (`std = 0.0062`) |
            | **Test PSNR dB (Higher is better)** | `22.3192` (`std = 2.3311`) | `20.2159` (`std = 2.3020`) |
            | **Test SSIM (Higher is better)** | `0.6924` (`std = 0.1197`) | `0.6092` (`std = 0.1259`) |
            | **Latent Mean / Std (128D)** | `-0.5972` / `10.5334` (range `[-53.52, 46.51]`) | `-0.0045` / `0.5272` (range `[-4.00, 3.91]`) |
            | **PCA 2D Explained Variance** | `22.00%` | `22.46%` |
            | **Silhouette (128D / PCA 2D / t-SNE 2D)** | `0.0750` / `0.2635` / `0.3070` | `0.0598` / `0.0315` / `0.0343` |

            ### Key Takeaways

            1. **Reconstruction Fidelity:** The standard CAE achieves measurably sharper reconstructions across every fruit class (`38%` lower MSE, `+2.10 dB` higher PSNR, `+0.083` higher SSIM) because its objective optimizes pixel accuracy without a latent prior penalty.
            2. **Latent Space Regularization vs. Separability:** Applying an 80-epoch KL warmup (`kl_weight = 1.0`) constrains the VAE latent distribution roughly 20x tighter around zero (`std = 0.53` vs. `10.53` for CAE). That unimodal Gaussian prior creates a dense, smooth manifold suitable for sampling and interpolation, while pulling class neighborhoods closer together (`t-SNE Silhouette = 0.0343` vs. `0.3070` for CAE).
            3. **Practical Choice:** Use the **CAE** when pixel-accurate compression and class-separable visual embeddings are the primary goal; use the **VAE** when a structured, continuous latent space for generative sampling and smooth cross-class interpolation is required.
            """
        )
    ]


def scan_indonesian_tokens(nb):
    pattern = re.compile(
        r"\b(dan|yang|untuk|dengan|dari|pada|gambar|latih|uji|kelas|apel|pisang|jeruk|rentang|laten|rekonstruksi|validasi|jumlah|sebelum|pelatihan|asli|variasi)\b",
        re.IGNORECASE,
    )
    hits = []
    for idx, cell in enumerate(nb.cells):
        for line_no, line in enumerate(cell.source.splitlines(), start=1):
            found = pattern.findall(line)
            if found:
                hits.append((idx, cell.cell_type, line_no, sorted(set(found)), line.strip()[:90]))
    return hits


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.4",
        },
    }

    nb.cells = (
        build_part1_cells()
        + build_part2_cells()
        + build_part3_cells()
        + build_part4_cells()
        + build_part5_cells()
        + build_part6_cells()
        + build_part7_cells()
        + build_part8_summary_cell()
    )

    with OUT_NB.open("w", encoding="utf-8", newline="\n") as f:
        nbf.write(nb, f)

    print(f"[OK] Built {OUT_NB} with {len(nb.cells)} cells.")
    magic_cells = [
        i
        for i, c in enumerate(nb.cells)
        if c.cell_type == "code" and ("%run" in c.source or "run_line_magic" in c.source)
    ]
    print(f"[CHECK] Cells with %run / run_line_magic: {magic_cells}")

    id_hits = scan_indonesian_tokens(nb)
    print(f"[CHECK] Potential Indonesian lines remaining: {len(id_hits)}")
    for hit in id_hits[:25]:
        print("  ", hit)


if __name__ == "__main__":
    main()

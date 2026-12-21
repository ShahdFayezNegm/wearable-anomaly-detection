
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_autoencoder import LSTMAutoencoder


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"

TRAIN_SEQUENCES_PATH = MODELS_DIR / "train_sequences.npy"
VAL_BASELINE_PATH = MODELS_DIR / "val_baseline_sequences.npy"
CALIBRATION_BASELINE_PATH = (
    MODELS_DIR / "calibration_baseline_sequences.npy"
)

MODEL_PATH = MODELS_DIR / "lstm_autoencoder.pt"
HISTORY_PATH = MODELS_DIR / "training_history.csv"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"

SEED = 42

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

EPOCHS = 50
PATIENCE = 7
MIN_DELTA = 1e-5

HIDDEN_DIM = 64
LATENT_DIM = 32
NUM_LAYERS = 2
DROPOUT = 0.2

THRESHOLD_PERCENTILE = 99


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Load and validate sequences
# ============================================================

def load_sequences(
    path: Path,
    split_name: str,
) -> np.ndarray:
    """Load and validate one sequence dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"{split_name} sequences not found:\n{path}"
        )

    sequences = np.load(path).astype(np.float32)

    if sequences.ndim != 3:
        raise ValueError(
            f"{split_name} sequences must have 3 dimensions. "
            f"Received shape: {sequences.shape}"
        )

    if len(sequences) == 0:
        raise ValueError(
            f"{split_name} sequences are empty."
        )

    if not np.isfinite(sequences).all():
        raise ValueError(
            f"{split_name} sequences contain NaN or infinite values."
        )

    return sequences


def validate_sequence_shapes(
    train_sequences: np.ndarray,
    val_sequences: np.ndarray,
    calibration_sequences: np.ndarray,
) -> None:
    """Ensure all datasets have compatible sequence dimensions."""

    expected_shape = train_sequences.shape[1:]

    datasets = {
        "VALIDATION": val_sequences,
        "CALIBRATION": calibration_sequences,
    }

    for name, sequences in datasets.items():

        if sequences.shape[1:] != expected_shape:
            raise ValueError(
                f"{name} sequence shape does not match TRAIN.\n"
                f"TRAIN: {train_sequences.shape}\n"
                f"{name}: {sequences.shape}"
            )


# ============================================================
# Reconstruction Error
# ============================================================

def calculate_reconstruction_errors(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Calculate mean squared reconstruction error per sequence."""

    model.eval()

    errors = []

    with torch.no_grad():

        for (batch,) in data_loader:

            batch = batch.to(device)

            reconstruction = model(batch)

            batch_errors = torch.mean(
                (batch - reconstruction) ** 2,
                dim=(1, 2),
            )

            errors.extend(batch_errors.cpu().numpy())

    errors = np.asarray(errors, dtype=np.float32)

    if len(errors) == 0:
        raise RuntimeError(
            "No reconstruction errors were calculated."
        )

    if not np.isfinite(errors).all():
        raise RuntimeError(
            "Reconstruction errors contain non-finite values."
        )

    return errors


# ============================================================
# Main
# ============================================================

def main() -> None:

    set_seed(SEED)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("LSTM Autoencoder Training")
    print("=" * 70)

    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --------------------------------------------------------
    # Load sequences
    # --------------------------------------------------------

    print("\n[1/7] Loading sequences...")

    train_sequences = load_sequences(
        TRAIN_SEQUENCES_PATH,
        "TRAIN",
    )

    val_sequences = load_sequences(
        VAL_BASELINE_PATH,
        "VALIDATION baseline",
    )

    calibration_sequences = load_sequences(
        CALIBRATION_BASELINE_PATH,
        "CALIBRATION baseline",
    )

    print(f"Train sequences: {train_sequences.shape}")
    print(f"Validation baseline sequences: {val_sequences.shape}")
    print(
        "Calibration baseline sequences: "
        f"{calibration_sequences.shape}"
    )

    # --------------------------------------------------------
    # Validate dimensions
    # --------------------------------------------------------

    print("\n[2/7] Validating sequence dimensions...")

    validate_sequence_shapes(
        train_sequences,
        val_sequences,
        calibration_sequences,
    )

    print("All sequence dimensions are compatible.")

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    print("\n[3/7] Creating DataLoaders...")

    train_tensor = torch.from_numpy(train_sequences)
    val_tensor = torch.from_numpy(val_sequences)
    calibration_tensor = torch.from_numpy(
        calibration_sequences
    )

    train_dataset = TensorDataset(train_tensor)
    val_dataset = TensorDataset(val_tensor)
    calibration_dataset = TensorDataset(
        calibration_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    input_dim = train_sequences.shape[2]

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    print("\nModel configuration:")
    print(f"Input dimension : {input_dim}")
    print(f"Hidden dimension: {HIDDEN_DIM}")
    print(f"Latent dimension: {LATENT_DIM}")
    print(f"Num layers      : {NUM_LAYERS}")
    print(f"Dropout         : {DROPOUT}")

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters      : {total_parameters:,}")

    # --------------------------------------------------------
    # Loss + Optimizer
    # --------------------------------------------------------

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Training with validation-based early stopping
    # --------------------------------------------------------

    print("\n[4/7] Starting training...")
    print("Validation is used for early stopping only.")
    print("-" * 70)

    history = []

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):

        # ====================================================
        # Train
        # ====================================================

        model.train()

        train_loss_sum = 0.0
        train_samples = 0

        for (batch,) in train_loader:

            batch = batch.to(device)

            optimizer.zero_grad()

            reconstruction = model(batch)

            loss = criterion(
                reconstruction,
                batch,
            )

            loss.backward()

            optimizer.step()

            batch_size = batch.size(0)

            train_loss_sum += loss.item() * batch_size
            train_samples += batch_size

        if train_samples == 0:
            raise RuntimeError(
                "No training samples were processed."
            )

        train_loss = train_loss_sum / train_samples

        # ====================================================
        # Validation
        # ====================================================

        model.eval()

        val_loss_sum = 0.0
        val_samples = 0

        with torch.no_grad():

            for (batch,) in val_loader:

                batch = batch.to(device)

                reconstruction = model(batch)

                loss = criterion(
                    reconstruction,
                    batch,
                )

                batch_size = batch.size(0)

                val_loss_sum += loss.item() * batch_size
                val_samples += batch_size

        if val_samples == 0:
            raise RuntimeError(
                "No validation samples were processed."
            )

        val_loss = val_loss_sum / val_samples

        # ====================================================
        # Save history
        # ====================================================

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # ====================================================
        # Early stopping
        # ====================================================

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "hidden_dim": HIDDEN_DIM,
                    "latent_dim": LATENT_DIM,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
                MODEL_PATH,
            )

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Reload best model
    # --------------------------------------------------------

    print("\n[5/7] Loading best model...")

    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Best model checkpoint was not created."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # Calibration reconstruction errors
    # --------------------------------------------------------

    print(
        "\n[6/7] Calculating CALIBRATION reconstruction errors..."
    )

    calibration_errors = calculate_reconstruction_errors(
        model=model,
        data_loader=calibration_loader,
        device=device,
    )

    # --------------------------------------------------------
    # Calculate threshold from CALIBRATION only
    # --------------------------------------------------------

    threshold = float(
        np.percentile(
            calibration_errors,
            THRESHOLD_PERCENTILE,
        )
    )

    threshold_statistics = {
        "threshold": threshold,
        "method": "calibration_baseline_99th_percentile",
        "percentile": THRESHOLD_PERCENTILE,
        "calibration_split": "calibration_baseline_sequences.npy",
        "num_calibration_sequences": int(
            len(calibration_errors)
        ),
        "mean_error": float(
            np.mean(calibration_errors)
        ),
        "std_error": float(
            np.std(calibration_errors)
        ),
        "min_error": float(
            np.min(calibration_errors)
        ),
        "median_error": float(
            np.median(calibration_errors)
        ),
        "max_error": float(
            np.max(calibration_errors)
        ),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "threshold_independent_of_early_stopping": True,
    }

    with open(
        THRESHOLD_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            threshold_statistics,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n[7/7] Training summary")

    print("\n" + "=" * 70)
    print("Training completed")
    print("=" * 70)

    print(f"Best epoch       : {best_epoch}")
    print(f"Best val loss    : {best_val_loss:.6f}")

    print("\nCalibration baseline reconstruction errors:")
    print(f"Mean   : {np.mean(calibration_errors):.6f}")
    print(f"Std    : {np.std(calibration_errors):.6f}")
    print(f"Median : {np.median(calibration_errors):.6f}")
    print(f"99th % : {threshold:.6f}")
    print(f"Max    : {np.max(calibration_errors):.6f}")

    print("\nThreshold source:")
    print("CALIBRATION baseline sequences only.")

    print("\nSaved files:")
    print(f"Model    : {MODEL_PATH}")
    print(f"History  : {HISTORY_PATH}")
    print(f"Threshold: {THRESHOLD_PATH}")

    print("=" * 70)


if __name__ == "__main__":
    main()

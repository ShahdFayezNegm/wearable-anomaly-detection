
from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.models.prepare_sequences import (
    apply_imputation,
    apply_scaler,
    build_baseline_sequences,
    load_split,
)
from src.models.train import (
    BATCH_SIZE,
    DROPOUT,
    HIDDEN_DIM,
    LATENT_DIM,
    LEARNING_RATE,
    MIN_DELTA,
    NUM_LAYERS,
    PATIENCE,
    SEED,
    WEIGHT_DECAY,
    calculate_reconstruction_errors,
    set_seed,
)


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
RETRAINING_DIR = MODELS_DIR / "retraining"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

TRAIN_SEQUENCES_PATH = MODELS_DIR / "train_sequences.npy"
VAL_BASELINE_PATH = MODELS_DIR / "val_baseline_sequences.npy"
CALIBRATION_BASELINE_PATH = (
    MODELS_DIR / "calibration_baseline_sequences.npy"
)

PROMOTION_HOLDOUT_BASELINE_PATH = (
    MODELS_DIR / "promotion_holdout_baseline_sequences.npy"
)
PROMOTION_HOLDOUT_EVAL_PATH = (
    MODELS_DIR / "promotion_holdout_eval_sequences.npy"
)

CURRENT_MODEL_PATH = MODELS_DIR / "lstm_autoencoder.pt"
CURRENT_THRESHOLD_PATH = MODELS_DIR / "threshold.json"

DEFAULT_CURRENT_DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "production_batch.csv"
)

DEFAULT_DRIFT_REPORT = MODELS_DIR / "drift_report.json"

CANDIDATE_MODEL_PATH = (
    RETRAINING_DIR / "candidate_model.pt"
)
CANDIDATE_THRESHOLD_PATH = (
    RETRAINING_DIR / "candidate_threshold.json"
)
CANDIDATE_HISTORY_PATH = (
    RETRAINING_DIR / "candidate_history.csv"
)

PROMOTION_EVALUATION_PATH = (
    RETRAINING_DIR / "promotion_holdout_evaluation.csv"
)

RETRAINING_REPORT_PATH = (
    MODELS_DIR / "retraining_report.json"
)


# ============================================================
# Configuration
# ============================================================

DEFAULT_EPOCHS = 50

CALIBRATION_PERCENTILE = 99

EXPECTED_THRESHOLD_METHOD = (
    "calibration_baseline_99th_percentile"
)


# ============================================================
# General validation
# ============================================================

def validate_sequences(
    sequences: np.ndarray,
    name: str,
) -> None:

    if not isinstance(sequences, np.ndarray):
        raise TypeError(
            f"{name} must be a NumPy array."
        )

    if sequences.ndim != 3:
        raise ValueError(
            f"{name} must be 3D. "
            f"Received shape: {sequences.shape}"
        )

    if len(sequences) == 0:
        raise ValueError(
            f"{name} contains no sequences."
        )

    if not np.isfinite(sequences).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )


def load_sequences(
    path: Path,
    name: str,
) -> np.ndarray:

    if not path.exists():
        raise FileNotFoundError(
            f"{name} file not found:\n{path}"
        )

    sequences = np.load(path).astype(np.float32)

    validate_sequences(
        sequences,
        name,
    )

    print(
        f"{name}: {sequences.shape}"
    )

    return sequences


def validate_matching_shapes(
    reference: np.ndarray,
    candidate: np.ndarray,
    reference_name: str,
    candidate_name: str,
) -> None:

    if reference.shape[1:] != candidate.shape[1:]:
        raise ValueError(
            f"{reference_name} and {candidate_name} "
            "have incompatible sequence shapes.\n"
            f"{reference_name}: {reference.shape}\n"
            f"{candidate_name}: {candidate.shape}"
        )


# ============================================================
# Candidate artifact cleanup
# ============================================================

def clear_candidate_artifacts() -> None:

    candidate_paths = [
        CANDIDATE_MODEL_PATH,
        CANDIDATE_THRESHOLD_PATH,
        CANDIDATE_HISTORY_PATH,
        PROMOTION_EVALUATION_PATH,
    ]

    print("\nCleaning previous candidate artifacts...")

    for path in candidate_paths:

        if path.exists():

            if not path.is_file():
                raise RuntimeError(
                    "Expected an artifact file, "
                    f"but found a non-file path:\n{path}"
                )

            path.unlink()

            print(f"Removed: {path.name}")

        else:
            print(f"Not found, skipping: {path.name}")

    remaining = [
        path.name
        for path in candidate_paths
        if path.exists()
    ]

    if remaining:
        raise RuntimeError(
            "Candidate cleanup was incomplete: "
            f"{remaining}"
        )

    print("Candidate artifact cleanup completed.")


# ============================================================
# Drift report
# ============================================================

def load_drift_report(
    path: Path,
) -> dict:

    if not path.exists():
        raise FileNotFoundError(
            f"Drift report not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError(
            "Drift report must contain a JSON object."
        )

    if report.get("status") != "completed":
        raise RuntimeError(
            "Drift detection did not complete successfully. "
            "Retraining is blocked."
        )

    detected = report.get("drift_detected")

    if not isinstance(detected, bool):
        raise ValueError(
            "drift_detected must be a boolean."
        )

    try:
        drift_rate = float(
            report["overall_drift_rate"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid overall_drift_rate in drift report."
        ) from exc

    if not np.isfinite(drift_rate):
        raise ValueError(
            "overall_drift_rate must be finite."
        )

    if not 0.0 <= drift_rate <= 1.0:
        raise ValueError(
            "overall_drift_rate must be between 0 and 1."
        )

    report["overall_drift_rate"] = drift_rate

    return report


# ============================================================
# Baseline model and threshold
# ============================================================

def load_model_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[dict, LSTMAutoencoder]:

    if not path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
    )

    required = {
        "model_state_dict",
        "input_dim",
        "hidden_dim",
        "latent_dim",
        "num_layers",
        "dropout",
    }

    missing = required - set(checkpoint)

    if missing:
        raise ValueError(
            f"Checkpoint is missing fields: {sorted(missing)}"
        )

    model = LSTMAutoencoder(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        latent_dim=int(checkpoint["latent_dim"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return checkpoint, model


def load_baseline_threshold() -> dict:

    if not CURRENT_THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Baseline threshold not found:\n"
            f"{CURRENT_THRESHOLD_PATH}"
        )

    with CURRENT_THRESHOLD_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Baseline threshold file must contain a JSON object."
        )

    if data.get("method") != EXPECTED_THRESHOLD_METHOD:
        raise RuntimeError(
            "The Baseline threshold is not calibrated using "
            "the independent Calibration split.\n"
            f"Expected method: {EXPECTED_THRESHOLD_METHOD}\n"
            f"Found method: {data.get('method')}\n"
            "Run the updated data pipeline and train.py first."
        )

    if data.get("threshold_independent_of_early_stopping") is not True:
        raise RuntimeError(
            "Baseline threshold is not confirmed as independent "
            "of early stopping."
        )

    try:
        threshold = float(data["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid Baseline threshold."
        ) from exc

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            f"Invalid Baseline threshold value: {threshold}"
        )

    return data


# ============================================================
# Current production-like batch
# ============================================================

def build_current_sequences(
    current_data_path: Path,
) -> np.ndarray:

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found:\n{PREPROCESSOR_PATH}"
        )

    print("\nPreparing current data batch...")

    current_df = load_split(
        current_data_path
    )

    with PREPROCESSOR_PATH.open("rb") as file:
        preprocessor = joblib.load(file)

    required = {
        "feature_columns",
        "train_medians",
        "scaler",
        "sequence_length",
    }

    missing = required - set(preprocessor)

    if missing:
        raise ValueError(
            "Preprocessor is missing required artifacts: "
            f"{sorted(missing)}"
        )

    feature_columns = preprocessor["feature_columns"]
    train_medians = preprocessor["train_medians"]
    scaler = preprocessor["scaler"]

    sequence_length = int(
        preprocessor["sequence_length"]
    )

    if sequence_length <= 0:
        raise ValueError(
            "Invalid sequence length in preprocessor."
        )

    missing_features = (
        set(feature_columns) - set(current_df.columns)
    )

    if missing_features:
        raise ValueError(
            "Current batch is missing model features: "
            f"{sorted(missing_features)}"
        )

    current_df = apply_imputation(
        current_df,
        feature_columns,
        train_medians,
    )

    current_df = apply_scaler(
        current_df,
        feature_columns,
        scaler,
    )

    current_sequences = build_baseline_sequences(
        current_df,
        feature_columns,
        sequence_length,
    )

    validate_sequences(
        current_sequences,
        "Current batch sequences",
    )

    print(
        f"Current batch sequences: {current_sequences.shape}"
    )

    return current_sequences


# ============================================================
# Model utilities
# ============================================================

def create_model(
    input_dim: int,
    device: torch.device,
) -> LSTMAutoencoder:

    return LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)


def save_checkpoint(
    model: nn.Module,
    input_dim: int,
    best_val_loss: float,
    best_epoch: int,
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "hidden_dim": HIDDEN_DIM,
            "latent_dim": LATENT_DIM,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
        },
        output_path,
    )


# ============================================================
# Data loaders
# ============================================================

def create_loader(
    sequences: np.ndarray,
    shuffle: bool,
) -> DataLoader:

    validate_sequences(
        sequences,
        "DataLoader input",
    )

    tensor = torch.from_numpy(
        sequences.astype(np.float32)
    )

    dataset = TensorDataset(tensor)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# Candidate training
# ============================================================

def train_candidate(
    train_sequences: np.ndarray,
    val_sequences: np.ndarray,
    device: torch.device,
    epochs: int,
) -> dict:

    validate_sequences(
        train_sequences,
        "Candidate training sequences",
    )

    validate_sequences(
        val_sequences,
        "Candidate validation sequences",
    )

    validate_matching_shapes(
        train_sequences,
        val_sequences,
        "Training",
        "Validation",
    )

    train_loader = create_loader(
        train_sequences,
        shuffle=True,
    )

    val_loader = create_loader(
        val_sequences,
        shuffle=False,
    )

    input_dim = train_sequences.shape[2]

    model = create_model(
        input_dim=input_dim,
        device=device,
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(1, epochs + 1):

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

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

            train_loss_sum += (
                loss.item() * batch_size
            )

            train_samples += batch_size

        train_loss = (
            train_loss_sum / train_samples
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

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

                val_loss_sum += (
                    loss.item() * batch_size
                )

                val_samples += batch_size

        val_loss = (
            val_loss_sum / val_samples
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            save_checkpoint(
                model=model,
                input_dim=input_dim,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                output_path=CANDIDATE_MODEL_PATH,
            )

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    if best_epoch == 0:
        raise RuntimeError(
            "Candidate training did not produce a valid checkpoint."
        )

    CANDIDATE_HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(history).to_csv(
        CANDIDATE_HISTORY_PATH,
        index=False,
    )

    return {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "epochs_completed": int(len(history)),
    }


# ============================================================
# Threshold calibration
# ============================================================

def calculate_threshold(
    model: nn.Module,
    calibration_sequences: np.ndarray,
    device: torch.device,
    output_path: Path,
    split_name: str,
) -> dict:

    validate_sequences(
        calibration_sequences,
        f"{split_name} calibration sequences",
    )

    loader = create_loader(
        calibration_sequences,
        shuffle=False,
    )

    errors = calculate_reconstruction_errors(
        model=model,
        data_loader=loader,
        device=device,
    )

    if len(errors) == 0 or not np.isfinite(errors).all():
        raise ValueError(
            f"Invalid reconstruction errors for {split_name}."
        )

    threshold = float(
        np.percentile(
            errors,
            CALIBRATION_PERCENTILE,
        )
    )

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            f"Invalid {split_name} threshold: {threshold}"
        )

    statistics = {
        "threshold": threshold,
        "method": EXPECTED_THRESHOLD_METHOD,
        "percentile": CALIBRATION_PERCENTILE,
        "calibration_split": "calibration_baseline_sequences.npy",
        "num_calibration_sequences": int(len(errors)),
        "mean_error": float(np.mean(errors)),
        "std_error": float(np.std(errors)),
        "min_error": float(np.min(errors)),
        "median_error": float(np.median(errors)),
        "max_error": float(np.max(errors)),
        "threshold_independent_of_early_stopping": True,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            statistics,
            file,
            indent=4,
        )

    print(
        f"{split_name} threshold: {threshold:.6f}"
    )

    return statistics


# ============================================================
# Holdout evaluation
# ============================================================

def evaluate_model(
    model: nn.Module,
    sequences: np.ndarray,
    threshold: float,
    device: torch.device,
    model_name: str,
    split_name: str,
) -> tuple[np.ndarray, dict]:

    validate_sequences(
        sequences,
        f"{model_name} {split_name}",
    )

    loader = create_loader(
        sequences,
        shuffle=False,
    )

    errors = calculate_reconstruction_errors(
        model=model,
        data_loader=loader,
        device=device,
    )

    if len(errors) != len(sequences):
        raise RuntimeError(
            f"{model_name} produced an unexpected error count "
            f"for {split_name}."
        )

    if not np.isfinite(errors).all():
        raise ValueError(
            f"{model_name} produced invalid errors "
            f"for {split_name}."
        )

    anomaly_flags = errors > threshold

    summary = {
        "model": model_name,
        "split": split_name,
        "num_sequences": int(len(errors)),
        "threshold": float(threshold),
        "mean_reconstruction_error": float(np.mean(errors)),
        "median_reconstruction_error": float(np.median(errors)),
        "std_reconstruction_error": float(np.std(errors)),
        "max_reconstruction_error": float(np.max(errors)),
        "threshold_exceedances": int(np.sum(anomaly_flags)),
        "threshold_exceedance_rate": float(
            np.mean(anomaly_flags)
        ),
    }

    return errors, summary


def evaluate_promotion_holdout(
    baseline_model: nn.Module,
    candidate_model: nn.Module,
    baseline_threshold: float,
    candidate_threshold: float,
    holdout_baseline: np.ndarray,
    holdout_eval: np.ndarray,
    device: torch.device,
) -> dict:

    print("\nEvaluating independent Promotion Holdout...")

    validate_matching_shapes(
        holdout_baseline,
        holdout_eval,
        "Promotion Holdout baseline",
        "Promotion Holdout evaluation",
    )

    baseline_normal_errors, baseline_normal_summary = (
        evaluate_model(
            model=baseline_model,
            sequences=holdout_baseline,
            threshold=baseline_threshold,
            device=device,
            model_name="baseline",
            split_name="promotion_holdout_baseline",
        )
    )

    candidate_normal_errors, candidate_normal_summary = (
        evaluate_model(
            model=candidate_model,
            sequences=holdout_baseline,
            threshold=candidate_threshold,
            device=device,
            model_name="candidate",
            split_name="promotion_holdout_baseline",
        )
    )

    baseline_eval_errors, baseline_eval_summary = (
        evaluate_model(
            model=baseline_model,
            sequences=holdout_eval,
            threshold=baseline_threshold,
            device=device,
            model_name="baseline",
            split_name="promotion_holdout_eval",
        )
    )

    candidate_eval_errors, candidate_eval_summary = (
        evaluate_model(
            model=candidate_model,
            sequences=holdout_eval,
            threshold=candidate_threshold,
            device=device,
            model_name="candidate",
            split_name="promotion_holdout_eval",
        )
    )

    # --------------------------------------------------------
    # Save row-level diagnostic results
    # --------------------------------------------------------

    evaluation_df = pd.DataFrame(
        {
            "sequence_index": np.arange(len(holdout_eval)),
            "baseline_reconstruction_error": baseline_eval_errors,
            "baseline_threshold": baseline_threshold,
            "baseline_threshold_exceeded": (
                baseline_eval_errors > baseline_threshold
            ),
            "candidate_reconstruction_error": candidate_eval_errors,
            "candidate_threshold": candidate_threshold,
            "candidate_threshold_exceeded": (
                candidate_eval_errors > candidate_threshold
            ),
        }
    )

    PROMOTION_EVALUATION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    evaluation_df.to_csv(
        PROMOTION_EVALUATION_PATH,
        index=False,
    )

    return {
        "evaluation_type": (
            "diagnostic_reconstruction_and_threshold_comparison"
        ),
        "ground_truth_available": False,
        "baseline_holdout_baseline": baseline_normal_summary,
        "candidate_holdout_baseline": candidate_normal_summary,
        "baseline_holdout_eval": baseline_eval_summary,
        "candidate_holdout_eval": candidate_eval_summary,
        "row_level_results_path": str(
            PROMOTION_EVALUATION_PATH
        ),
        "promotion_criteria_satisfied": False,
        "promotion_eligible": False,
        "promotion_block_reason": (
            "No ground-truth anomaly labels are available. "
            "Reconstruction errors and threshold exceedance rates "
            "cannot establish superior anomaly detection."
        ),
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    parser = ArgumentParser(
        description="Drift-triggered candidate retraining."
    )

    parser.add_argument(
        "--current-data",
        type=Path,
        default=DEFAULT_CURRENT_DATA,
        help="Current production-like feature batch.",
    )

    parser.add_argument(
        "--drift-report",
        type=Path,
        default=DEFAULT_DRIFT_REPORT,
        help="Drift detection JSON report.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--promote",
        action="store_true",
        help=(
            "Request candidate promotion. "
            "Promotion remains blocked without ground-truth "
            "anomaly evaluation."
        ),
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError(
            "--epochs must be greater than zero."
        )

    set_seed(SEED)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RETRAINING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("Drift-Triggered Candidate Retraining")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Maximum epochs: {args.epochs}")

    # --------------------------------------------------------
    # 1. Check drift
    # --------------------------------------------------------

    print("\n[1/7] Checking drift report...")

    drift_report = load_drift_report(
        args.drift_report
    )

    drift_detected = drift_report["drift_detected"]

    print(
        f"Drift detected: {drift_detected}"
    )

    print(
        "Overall drift rate: "
        f"{drift_report['overall_drift_rate']:.2%}"
    )

    if not drift_detected:

        print("\nNo drift detected.")
        print("Candidate retraining skipped.")

        return

    # --------------------------------------------------------
    # 2. Load all required independent datasets
    # --------------------------------------------------------

    print("\n[2/7] Loading model datasets...")

    train_sequences = load_sequences(
        TRAIN_SEQUENCES_PATH,
        "Training sequences",
    )

    val_sequences = load_sequences(
        VAL_BASELINE_PATH,
        "Validation baseline sequences",
    )

    calibration_sequences = load_sequences(
        CALIBRATION_BASELINE_PATH,
        "Calibration baseline sequences",
    )

    holdout_baseline = load_sequences(
        PROMOTION_HOLDOUT_BASELINE_PATH,
        "Promotion Holdout baseline sequences",
    )

    holdout_eval = load_sequences(
        PROMOTION_HOLDOUT_EVAL_PATH,
        "Promotion Holdout evaluation sequences",
    )

    validate_matching_shapes(
        train_sequences,
        val_sequences,
        "Training",
        "Validation",
    )

    validate_matching_shapes(
        train_sequences,
        calibration_sequences,
        "Training",
        "Calibration",
    )

    validate_matching_shapes(
        train_sequences,
        holdout_baseline,
        "Training",
        "Promotion Holdout baseline",
    )

    validate_matching_shapes(
        train_sequences,
        holdout_eval,
        "Training",
        "Promotion Holdout evaluation",
    )

    # --------------------------------------------------------
    # 3. Load the current Baseline and its calibrated threshold
    # --------------------------------------------------------

    print("\n[3/7] Loading Baseline model and threshold...")

    baseline_checkpoint, baseline_model = load_model_checkpoint(
        CURRENT_MODEL_PATH,
        device,
    )

    baseline_threshold_data = load_baseline_threshold()

    baseline_threshold = float(
        baseline_threshold_data["threshold"]
    )

    if int(baseline_checkpoint["input_dim"]) != train_sequences.shape[2]:
        raise ValueError(
            "Baseline model input dimension does not match "
            "the prepared training sequences."
        )

    print(
        f"Baseline threshold: {baseline_threshold:.6f}"
    )

    # --------------------------------------------------------
    # 4. Prepare current batch and combined training data
    # --------------------------------------------------------

    print("\n[4/7] Preparing current data batch...")

    current_sequences = build_current_sequences(
        args.current_data
    )

    validate_matching_shapes(
        train_sequences,
        current_sequences,
        "Training",
        "Current batch",
    )

    combined_train = np.concatenate(
        [
            train_sequences,
            current_sequences,
        ],
        axis=0,
    )

    validate_sequences(
        combined_train,
        "Combined candidate training sequences",
    )

    print(
        f"Original training sequences: {len(train_sequences):,}"
    )

    print(
        f"Current batch sequences: {len(current_sequences):,}"
    )

    print(
        f"Combined training sequences: {len(combined_train):,}"
    )

    # --------------------------------------------------------
    # 5. Train Candidate using Train + Validation only
    # --------------------------------------------------------

    clear_candidate_artifacts()

    print("\n[5/7] Training Candidate model...")

    training_result = train_candidate(
        train_sequences=combined_train,
        val_sequences=val_sequences,
        device=device,
        epochs=args.epochs,
    )

    _, candidate_model = load_model_checkpoint(
        CANDIDATE_MODEL_PATH,
        device,
    )

    # --------------------------------------------------------
    # 6. Calibrate Candidate using Calibration only
    # --------------------------------------------------------

    print("\n[6/7] Calibrating Candidate threshold...")

    candidate_threshold_data = calculate_threshold(
        model=candidate_model,
        calibration_sequences=calibration_sequences,
        device=device,
        output_path=CANDIDATE_THRESHOLD_PATH,
        split_name="Candidate",
    )

    candidate_threshold = float(
        candidate_threshold_data["threshold"]
    )

    # --------------------------------------------------------
    # 7. Evaluate both models on the same Promotion Holdout
    # --------------------------------------------------------

    print("\n[7/7] Evaluating Baseline and Candidate...")

    holdout_evaluation = evaluate_promotion_holdout(
        baseline_model=baseline_model,
        candidate_model=candidate_model,
        baseline_threshold=baseline_threshold,
        candidate_threshold=candidate_threshold,
        holdout_baseline=holdout_baseline,
        holdout_eval=holdout_eval,
        device=device,
    )

    # --------------------------------------------------------
    # Promotion safety gate
    # --------------------------------------------------------

    promoted = False

    promotion_blocked = bool(args.promote)

    promotion_block_reason = (
        "Promotion is disabled because no ground-truth "
        "anomaly labels are available. Holdout diagnostics "
        "alone cannot establish improved anomaly detection."
    )

    if args.promote:

        print("\nCandidate promotion BLOCKED.")
        print(promotion_block_reason)

    else:

        print("\nPromotion was not requested.")
        print("Candidate remains an unpromoted artifact.")

    print(
        "\nThe current Baseline model and threshold "
        "were not modified."
    )

    # --------------------------------------------------------
    # Retraining report
    # --------------------------------------------------------

    report = {
        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "device": str(device),
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(
            training_result["epochs_completed"]
        ),

        "drift_status": drift_report["status"],
        "drift_detected": bool(drift_detected),
        "overall_drift_rate": float(
            drift_report["overall_drift_rate"]
        ),

        "current_data": str(args.current_data),
        "current_data_is_synthetic_test_batch": True,

        "original_train_sequences": int(
            len(train_sequences)
        ),
        "current_sequences": int(
            len(current_sequences)
        ),
        "combined_train_sequences": int(
            len(combined_train)
        ),
        "validation_sequences": int(
            len(val_sequences)
        ),
        "calibration_sequences": int(
            len(calibration_sequences)
        ),
        "promotion_holdout_baseline_sequences": int(
            len(holdout_baseline)
        ),
        "promotion_holdout_eval_sequences": int(
            len(holdout_eval)
        ),

        "baseline_threshold": float(
            baseline_threshold
        ),
        "baseline_threshold_method": (
            baseline_threshold_data["method"]
        ),

        "candidate_best_epoch": int(
            training_result["best_epoch"]
        ),
        "candidate_best_val_loss": float(
            training_result["best_val_loss"]
        ),
        "candidate_threshold": float(
            candidate_threshold
        ),
        "candidate_threshold_method": (
            candidate_threshold_data["method"]
        ),

        "candidate_trained": True,
        "candidate_saved": CANDIDATE_MODEL_PATH.exists(),
        "candidate_threshold_saved": (
            CANDIDATE_THRESHOLD_PATH.exists()
        ),

        "independent_promotion_holdout_available": True,
        "holdout_evaluation": holdout_evaluation,

        "ground_truth_anomaly_labels_available": False,
        "evaluation_passed": None,

        "promotion_requested": bool(args.promote),
        "promotion_blocked": promotion_blocked,
        "promotion_block_reason": (
            promotion_block_reason
            if promotion_blocked
            else None
        ),

        "promoted": promoted,
        "archive_path": None,
    }

    RETRAINING_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with RETRAINING_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("Candidate Retraining Completed")
    print("=" * 70)

    print(
        f"Candidate model: {CANDIDATE_MODEL_PATH}"
    )

    print(
        f"Candidate threshold: {CANDIDATE_THRESHOLD_PATH}"
    )

    print(
        f"Holdout comparison: {PROMOTION_EVALUATION_PATH}"
    )

    print(
        f"Retraining report: {RETRAINING_REPORT_PATH}"
    )

    print(
        f"Promoted: {promoted}"
    )


if __name__ == "__main__":
    main()

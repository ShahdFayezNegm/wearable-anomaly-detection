
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_DIR / "train_features.csv"
VAL_FILE = DATA_DIR / "val_features.csv"
CALIBRATION_FILE = DATA_DIR / "calibration_features.csv"
PROMOTION_HOLDOUT_FILE = DATA_DIR / "promotion_holdout_features.csv"
TEST_FILE = DATA_DIR / "test_features.csv"

PREPROCESSOR_FILE = MODEL_DIR / "preprocessor.pkl"

TRAIN_SEQUENCES_FILE = MODEL_DIR / "train_sequences.npy"

VAL_BASELINE_SEQUENCES_FILE = (
    MODEL_DIR / "val_baseline_sequences.npy"
)

CALIBRATION_BASELINE_SEQUENCES_FILE = (
    MODEL_DIR / "calibration_baseline_sequences.npy"
)

PROMOTION_HOLDOUT_BASELINE_SEQUENCES_FILE = (
    MODEL_DIR / "promotion_holdout_baseline_sequences.npy"
)

PROMOTION_HOLDOUT_EVAL_SEQUENCES_FILE = (
    MODEL_DIR / "promotion_holdout_eval_sequences.npy"
)

PROMOTION_HOLDOUT_EVAL_METADATA_FILE = (
    MODEL_DIR / "promotion_holdout_eval_metadata.csv"
)

VAL_EVAL_SEQUENCES_FILE = (
    MODEL_DIR / "val_eval_sequences.npy"
)

TEST_BASELINE_SEQUENCES_FILE = (
    MODEL_DIR / "test_baseline_sequences.npy"
)

TEST_EVAL_SEQUENCES_FILE = (
    MODEL_DIR / "test_eval_sequences.npy"
)


# ============================================================
# Configuration
# ============================================================

SEQUENCE_LENGTH = 12

EXPECTED_WINDOW_INTERVAL = pd.Timedelta(seconds=10)

EXCLUDE_COLUMNS = {
    "timestamp",
    "subject_id",
    "participant_id",
    "session_type",
    "protocol_stage",
    "is_baseline",
}

METADATA_COLUMNS = [
    "timestamp",
    "subject_id",
    "participant_id",
    "session_type",
    "protocol_stage",
    "is_baseline",
]


# ============================================================
# Load split
# ============================================================

def load_split(path: Path) -> pd.DataFrame:
    """Load one labeled feature split."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp"])

    required_columns = {
        "timestamp",
        "subject_id",
        "participant_id",
        "session_type",
        "protocol_stage",
        "is_baseline",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {path.name}: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"Split is empty: {path}")

    if df["participant_id"].isna().any():
        raise ValueError(
            f"Missing participant_id values in {path.name}."
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            f"Invalid or missing timestamps in {path.name}."
        )

    return df


# ============================================================
# Feature selection and schema validation
# ============================================================

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select numerical model features only."""

    feature_columns = [
        column
        for column in df.columns
        if (
            column not in EXCLUDE_COLUMNS
            and pd.api.types.is_numeric_dtype(df[column])
        )
    ]

    if not feature_columns:
        raise ValueError("No numerical feature columns found.")

    return feature_columns


def validate_feature_schema(
    splits: dict[str, pd.DataFrame],
    feature_columns: list[str],
) -> None:
    """Ensure every split contains the same model features."""

    for split_name, df in splits.items():

        missing = [
            column
            for column in feature_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{split_name} is missing model features: {missing}"
            )

        non_numeric = [
            column
            for column in feature_columns
            if not pd.api.types.is_numeric_dtype(df[column])
        ]

        if non_numeric:
            raise ValueError(
                f"{split_name} has non-numeric model features: "
                f"{non_numeric}"
            )


# ============================================================
# Participant leakage check
# ============================================================

def validate_participant_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    calibration_df: pd.DataFrame | None = None,
    promotion_holdout_df: pd.DataFrame | None = None,
) -> None:
    """
    Ensure no participant appears in more than one split.

    The first three arguments preserve compatibility with
    existing calls and tests.
    """

    splits = {
        "TRAIN": train_df,
        "VALIDATION": val_df,
        "TEST": test_df,
    }

    if calibration_df is not None:
        splits["CALIBRATION"] = calibration_df

    if promotion_holdout_df is not None:
        splits["PROMOTION_HOLDOUT"] = promotion_holdout_df

    participant_sets = {
        name: set(df["participant_id"].dropna().unique())
        for name, df in splits.items()
    }

    for name, participant_ids in participant_sets.items():
        if not participant_ids:
            raise RuntimeError(
                f"{name} contains no participants."
            )

    names = list(participant_sets)

    for index, first_name in enumerate(names):
        for second_name in names[index + 1:]:

            overlap = (
                participant_sets[first_name]
                & participant_sets[second_name]
            )

            if overlap:
                raise RuntimeError(
                    "Participant leakage between "
                    f"{first_name} and {second_name}: "
                    f"{sorted(overlap)}"
                )


# ============================================================
# Missing value handling
# ============================================================

def fit_train_medians(
    train_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    """Learn imputation values from TRAIN only."""

    medians = (
        train_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .median()
    )

    if medians.isna().any():
        invalid_features = medians[medians.isna()].index.tolist()

        raise ValueError(
            "Cannot calculate TRAIN medians for: "
            f"{invalid_features}"
        )

    return medians


def apply_imputation(
    df: pd.DataFrame,
    feature_columns: list[str],
    medians: pd.Series,
) -> pd.DataFrame:
    """Apply train-derived median imputation."""

    df = df.copy()

    df[feature_columns] = (
        df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(medians)
    )

    remaining = (
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    if remaining > 0:
        raise ValueError(
            "Missing values remain after imputation."
        )

    if not np.isfinite(
        df[feature_columns].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Non-finite values remain after imputation."
        )

    return df


# ============================================================
# Scaling
# ============================================================

def fit_scaler(
    train_df: pd.DataFrame,
    feature_columns: list[str],
) -> StandardScaler:
    """Fit StandardScaler using TRAIN BASELINE windows only."""

    baseline_df = train_df[
        train_df["is_baseline"].astype(bool)
    ].copy()

    if baseline_df.empty:
        raise ValueError(
            "No TRAIN baseline windows were found."
        )

    scaler = StandardScaler()

    scaler.fit(
        baseline_df[feature_columns].to_numpy()
    )

    return scaler


def apply_scaler(
    df: pd.DataFrame,
    feature_columns: list[str],
    scaler: StandardScaler,
) -> pd.DataFrame:
    """Apply scaler fitted on TRAIN baseline."""

    df = df.copy()

    df[feature_columns] = scaler.transform(
        df[feature_columns].to_numpy()
    )

    if not np.isfinite(
        df[feature_columns].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Non-finite values found after scaling."
        )

    return df


# ============================================================
# Sequence helpers
# ============================================================

def append_segment_sequences(
    values: np.ndarray,
    sequence_length: int,
    sequences: list,
) -> None:
    """Append sliding-window sequences from one continuous segment."""

    if len(values) < sequence_length:
        return

    for start in range(len(values) - sequence_length + 1):
        end = start + sequence_length
        sequences.append(values[start:end])


def stack_sequences(sequences: list) -> np.ndarray:
    """Stack collected sequences into a float32 array."""

    if not sequences:
        raise RuntimeError("No sequences were created.")

    return np.stack(sequences).astype(np.float32)


# ============================================================
# Build sequences
# ============================================================

def build_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
) -> np.ndarray:
    """
    Build temporal sequences.

    Sequences never cross participant, subject, session,
    or timestamp-gap boundaries.
    """

    if sequence_length <= 0:
        raise ValueError(
            "sequence_length must be greater than zero."
        )

    sequences = []

    grouped = df.groupby(
        ["participant_id", "subject_id", "session_type"],
        sort=False,
    )

    for _, group in grouped:

        group = (
            group.sort_values("timestamp")
            .reset_index(drop=True)
        )

        timestamps = pd.to_datetime(group["timestamp"])

        values = group[feature_columns].to_numpy(
            dtype=np.float32
        )

        if len(values) < sequence_length:
            continue

        segment_start = 0

        for index in range(1, len(group)):

            time_difference = (
                timestamps.iloc[index]
                - timestamps.iloc[index - 1]
            )

            if time_difference != EXPECTED_WINDOW_INTERVAL:

                append_segment_sequences(
                    values[segment_start:index],
                    sequence_length,
                    sequences,
                )

                segment_start = index

        append_segment_sequences(
            values[segment_start:],
            sequence_length,
            sequences,
        )

    return stack_sequences(sequences)


# ============================================================
# Build sequence metadata
# ============================================================

def build_sequence_metadata(
    df: pd.DataFrame,
    sequence_length: int,
) -> pd.DataFrame:
    """
    Build metadata aligned exactly with build_sequences().

    Each row represents the final window of one sequence.
    """

    if sequence_length <= 0:
        raise ValueError(
            "sequence_length must be greater than zero."
        )

    missing_columns = [
        column
        for column in METADATA_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    metadata_rows = []

    grouped = df.groupby(
        ["participant_id", "subject_id", "session_type"],
        sort=False,
    )

    for _, group in grouped:

        group = (
            group.sort_values("timestamp")
            .reset_index(drop=True)
        )

        timestamps = pd.to_datetime(group["timestamp"])

        if len(group) < sequence_length:
            continue

        segment_start = 0

        for index in range(1, len(group)):

            time_difference = (
                timestamps.iloc[index]
                - timestamps.iloc[index - 1]
            )

            if time_difference != EXPECTED_WINDOW_INTERVAL:

                segment_end = index

                for end_idx in range(
                    segment_start + sequence_length - 1,
                    segment_end,
                ):
                    row = group.iloc[end_idx]

                    metadata_rows.append({
                        column: row[column]
                        for column in METADATA_COLUMNS
                    })

                segment_start = index

        segment_end = len(group)

        for end_idx in range(
            segment_start + sequence_length - 1,
            segment_end,
        ):
            row = group.iloc[end_idx]

            metadata_rows.append({
                column: row[column]
                for column in METADATA_COLUMNS
            })

    if not metadata_rows:
        raise RuntimeError(
            "No sequence metadata rows were created."
        )

    return pd.DataFrame(
        metadata_rows,
        columns=METADATA_COLUMNS,
    ).reset_index(drop=True)


# ============================================================
# Build baseline-only sequences
# ============================================================

def build_baseline_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
) -> np.ndarray:
    """
    Build baseline-only sequences.

    A sequence never crosses:
        - non-baseline windows
        - protocol-stage boundaries
        - timestamp gaps
        - participant/session boundaries
    """

    if sequence_length <= 0:
        raise ValueError(
            "sequence_length must be greater than zero."
        )

    sequences = []

    grouped = df.groupby(
        ["participant_id", "subject_id", "session_type"],
        sort=False,
    )

    for _, group in grouped:

        group = (
            group.sort_values("timestamp")
            .reset_index(drop=True)
        )

        timestamps = pd.to_datetime(group["timestamp"])

        baseline_flags = (
            group["is_baseline"]
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )

        stages = (
            group["protocol_stage"]
            .astype("string")
            .fillna("__MISSING_STAGE__")
            .to_numpy()
        )

        values = group[feature_columns].to_numpy(
            dtype=np.float32
        )

        segment_start = None

        for index in range(len(group)):

            if not baseline_flags[index]:

                if segment_start is not None:
                    append_segment_sequences(
                        values[segment_start:index],
                        sequence_length,
                        sequences,
                    )

                    segment_start = None

                continue

            if segment_start is None:
                segment_start = index
                continue

            time_difference = (
                timestamps.iloc[index]
                - timestamps.iloc[index - 1]
            )

            stage_changed = (
                stages[index] != stages[index - 1]
            )

            if (
                time_difference != EXPECTED_WINDOW_INTERVAL
                or stage_changed
            ):
                append_segment_sequences(
                    values[segment_start:index],
                    sequence_length,
                    sequences,
                )

                segment_start = index

        if segment_start is not None:
            append_segment_sequences(
                values[segment_start:],
                sequence_length,
                sequences,
            )

    return stack_sequences(sequences)


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 70)
    print("Preparing LSTM sequences - Five-Way Participant Split")
    print("=" * 70)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load all five datasets
    # --------------------------------------------------------

    print("\n[1/9] Loading five feature splits...")

    train_df = load_split(TRAIN_FILE)
    val_df = load_split(VAL_FILE)
    calibration_df = load_split(CALIBRATION_FILE)
    promotion_holdout_df = load_split(PROMOTION_HOLDOUT_FILE)
    test_df = load_split(TEST_FILE)

    splits = {
        "TRAIN": train_df,
        "VALIDATION": val_df,
        "CALIBRATION": calibration_df,
        "PROMOTION_HOLDOUT": promotion_holdout_df,
        "TEST": test_df,
    }

    for name, df in splits.items():
        print(
            f"{name} rows: {len(df):,} | "
            f"participants: "
            f"{df['participant_id'].nunique()}"
        )

    # --------------------------------------------------------
    # 2. Validate participant separation
    # --------------------------------------------------------

    print("\n[2/9] Checking participant leakage...")

    validate_participant_split(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        calibration_df=calibration_df,
        promotion_holdout_df=promotion_holdout_df,
    )

    print("No participant leakage detected.")

    # --------------------------------------------------------
    # 3. Feature selection and schema validation
    # --------------------------------------------------------

    print("\n[3/9] Selecting and validating numerical features...")

    feature_columns = get_feature_columns(train_df)

    validate_feature_schema(
        splits,
        feature_columns,
    )

    print(f"Number of features: {len(feature_columns)}")

    # --------------------------------------------------------
    # 4. Fit imputation on TRAIN only
    # --------------------------------------------------------

    print("\n[4/9] Fitting imputation on TRAIN only...")

    train_medians = fit_train_medians(
        train_df,
        feature_columns,
    )

    processed_splits = {}

    for name, df in splits.items():
        processed_splits[name] = apply_imputation(
            df,
            feature_columns,
            train_medians,
        )

    # --------------------------------------------------------
    # 5. Fit scaler on TRAIN BASELINE only
    # --------------------------------------------------------

    print("\n[5/9] Fitting scaler on TRAIN baseline only...")

    scaler = fit_scaler(
        processed_splits["TRAIN"],
        feature_columns,
    )

    for name in processed_splits:
        processed_splits[name] = apply_scaler(
            processed_splits[name],
            feature_columns,
            scaler,
        )

    train_df = processed_splits["TRAIN"]
    val_df = processed_splits["VALIDATION"]
    calibration_df = processed_splits["CALIBRATION"]
    promotion_holdout_df = processed_splits["PROMOTION_HOLDOUT"]
    test_df = processed_splits["TEST"]

    # --------------------------------------------------------
    # 6. Build TRAIN sequences
    # --------------------------------------------------------

    print("\n[6/9] Building TRAIN baseline sequences...")

    train_sequences = build_baseline_sequences(
        train_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    # --------------------------------------------------------
    # 7. Build validation and calibration sequences
    # --------------------------------------------------------

    print("\n[7/9] Building validation and calibration sequences...")

    val_baseline_sequences = build_baseline_sequences(
        val_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    val_eval_sequences = build_sequences(
        val_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    calibration_baseline_sequences = build_baseline_sequences(
        calibration_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    # --------------------------------------------------------
    # 8. Build promotion holdout and final test sequences
    # --------------------------------------------------------

    print("\n[8/9] Building promotion holdout and test sequences...")

    promotion_holdout_baseline_sequences = build_baseline_sequences(
        promotion_holdout_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    promotion_holdout_eval_sequences = build_sequences(
        promotion_holdout_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    promotion_holdout_eval_metadata = build_sequence_metadata(
        promotion_holdout_df,
        SEQUENCE_LENGTH,
    )

    if (
        len(promotion_holdout_eval_sequences)
        != len(promotion_holdout_eval_metadata)
    ):
        raise RuntimeError(
            "Promotion holdout sequence/metadata alignment failed: "
            f"{len(promotion_holdout_eval_sequences)} sequences vs "
            f"{len(promotion_holdout_eval_metadata)} metadata rows."
        )

    test_baseline_sequences = build_baseline_sequences(
        test_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    test_eval_sequences = build_sequences(
        test_df,
        feature_columns,
        SEQUENCE_LENGTH,
    )

    # --------------------------------------------------------
    # 9. Save preprocessing and sequence artifacts
    # --------------------------------------------------------

    print("\n[9/9] Saving preprocessing and sequence artifacts...")

    preprocessor = {
        "scaler": scaler,
        "train_medians": train_medians,
        "feature_columns": feature_columns,
        "sequence_length": SEQUENCE_LENGTH,
        "train_participants": sorted(
            train_df["participant_id"].unique().tolist()
        ),
        "validation_participants": sorted(
            val_df["participant_id"].unique().tolist()
        ),
        "calibration_participants": sorted(
            calibration_df["participant_id"].unique().tolist()
        ),
        "promotion_holdout_participants": sorted(
            promotion_holdout_df["participant_id"].unique().tolist()
        ),
        "test_participants": sorted(
            test_df["participant_id"].unique().tolist()
        ),
    }

    joblib.dump(preprocessor, PREPROCESSOR_FILE)

    artifacts = {
        TRAIN_SEQUENCES_FILE: train_sequences,
        VAL_BASELINE_SEQUENCES_FILE: val_baseline_sequences,
        VAL_EVAL_SEQUENCES_FILE: val_eval_sequences,
        CALIBRATION_BASELINE_SEQUENCES_FILE: (
            calibration_baseline_sequences
        ),
        PROMOTION_HOLDOUT_BASELINE_SEQUENCES_FILE: (
            promotion_holdout_baseline_sequences
        ),
        PROMOTION_HOLDOUT_EVAL_SEQUENCES_FILE: (
            promotion_holdout_eval_sequences
        ),
        TEST_BASELINE_SEQUENCES_FILE: test_baseline_sequences,
        TEST_EVAL_SEQUENCES_FILE: test_eval_sequences,
    }

    for path, sequences in artifacts.items():
        np.save(path, sequences)

    promotion_holdout_eval_metadata.to_csv(
        PROMOTION_HOLDOUT_EVAL_METADATA_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SEQUENCE PREPARATION SUMMARY")
    print("=" * 70)

    print(f"TRAIN baseline sequences: {train_sequences.shape}")
    print(f"VALIDATION baseline sequences: {val_baseline_sequences.shape}")
    print(f"VALIDATION evaluation sequences: {val_eval_sequences.shape}")
    print(
        "CALIBRATION baseline sequences: "
        f"{calibration_baseline_sequences.shape}"
    )
    print(
        "PROMOTION HOLDOUT baseline sequences: "
        f"{promotion_holdout_baseline_sequences.shape}"
    )
    print(
        "PROMOTION HOLDOUT evaluation sequences: "
        f"{promotion_holdout_eval_sequences.shape}"
    )
    print(
        "PROMOTION HOLDOUT metadata rows: "
        f"{len(promotion_holdout_eval_metadata):,}"
    )
    print(f"TEST baseline sequences: {test_baseline_sequences.shape}")
    print(f"TEST evaluation sequences: {test_eval_sequences.shape}")

    print(f"Feature count: {len(feature_columns)}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")

    print("\nPreprocessing safeguards:")
    print("- Imputation fitted on TRAIN only.")
    print("- Scaler fitted on TRAIN baseline only.")
    print("- Calibration is separate from training and validation.")
    print("- Promotion holdout is separate from training and calibration.")
    print("- Final TEST remains separate from the promotion process.")

    print("\nSaved artifacts:")
    for path in artifacts:
        print(f"- {path.relative_to(PROJECT_ROOT)}")

    print(
        f"- {PROMOTION_HOLDOUT_EVAL_METADATA_FILE.relative_to(PROJECT_ROOT)}"
    )

    print("=" * 70)
    print("Sequence preparation completed successfully.")


if __name__ == "__main__":
    main()

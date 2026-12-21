
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

SOURCE_FILE = DATA_DIR / "train_features.csv"

OUTPUT_FILE = DATA_DIR / "production_batch.csv"


# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42

NUMBER_OF_GROUPS = 4

ACC_SHIFT_STD_MULTIPLIER = 1.5


EXCLUDED_COLUMNS = {
    "timestamp",
    "subject_id",
    "participant_id",
    "session_type",
    "protocol_stage",
    "is_baseline",
}


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 70)
    print("Generating Simulated Production Batch")
    print("=" * 70)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found:\n{SOURCE_FILE}"
        )

    df = pd.read_csv(
        SOURCE_FILE,
        parse_dates=["timestamp"],
    )

    required_columns = {
        "timestamp",
        "subject_id",
        "participant_id",
        "session_type",
        "protocol_stage",
        "is_baseline",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise RuntimeError("Training feature file is empty.")

    if df["participant_id"].isna().any():
        raise ValueError(
            "Training data contains missing participant IDs."
        )

    # --------------------------------------------------------
    # Verify source is the Train split
    # --------------------------------------------------------

    train_participants = set(
        df["participant_id"].astype(str).unique()
    )

    if not train_participants:
        raise RuntimeError(
            "No training participants found."
        )

    print(
        f"\nVerified source: {SOURCE_FILE.name}"
    )

    print(
        f"Train participants: {len(train_participants)}"
    )

    # --------------------------------------------------------
    # Select baseline rows
    # --------------------------------------------------------

    baseline_df = df[
        df["is_baseline"] == True
    ].copy()

    if baseline_df.empty:
        raise RuntimeError(
            "No baseline rows found."
        )

    # --------------------------------------------------------
    # Select complete participant/session groups
    # --------------------------------------------------------

    group_columns = [
        "participant_id",
        "subject_id",
        "session_type",
    ]

    available_groups = (
        baseline_df[group_columns]
        .drop_duplicates()
    )

    selected_groups = available_groups.sample(
        n=min(NUMBER_OF_GROUPS, len(available_groups)),
        random_state=RANDOM_STATE,
    )

    production = baseline_df.merge(
        selected_groups,
        on=group_columns,
        how="inner",
        validate="many_to_one",
    )

    if production.empty:
        raise RuntimeError(
            "No production rows were selected."
        )

    selected_participants = set(
        production["participant_id"].astype(str).unique()
    )

    # --------------------------------------------------------
    # Verify no participant outside Train was selected
    # --------------------------------------------------------

    unexpected_participants = (
        selected_participants - train_participants
    )

    if unexpected_participants:
        raise RuntimeError(
            "Data leakage detected: selected participants "
            "are not part of the Train split: "
            f"{sorted(unexpected_participants)}"
        )

    print(
        f"\nSelected groups: {len(selected_groups)}"
    )

    print(
        f"Selected Train participants: "
        f"{len(selected_participants)}"
    )

    print(
        f"Production rows: {len(production):,}"
    )

    # --------------------------------------------------------
    # Apply synthetic distribution shift
    # --------------------------------------------------------

    acc_features = [
        column
        for column in production.columns
        if column.startswith("ACC_")
        and column not in EXCLUDED_COLUMNS
        and pd.api.types.is_numeric_dtype(
            production[column]
        )
    ]

    if not acc_features:
        raise RuntimeError(
            "No ACC features found."
        )

    rng = np.random.default_rng(RANDOM_STATE)

    print(
        f"Shifted ACC features: {len(acc_features)}"
    )

    for feature in acc_features:

        feature_std = production[feature].std()

        if not np.isfinite(feature_std) or feature_std == 0:
            continue

        shift = ACC_SHIFT_STD_MULTIPLIER * feature_std

        noise = rng.normal(
            loc=shift,
            scale=0.05 * feature_std,
            size=len(production),
        )

        production[feature] = (
            production[feature] + noise
        )

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    production = (
        production
        .sort_values(
            [
                "participant_id",
                "subject_id",
                "session_type",
                "timestamp",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    production.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved simulated production batch:"
        f"\n{OUTPUT_FILE}"
    )

    print(
        f"Rows: {len(production):,}"
    )

    print(
        f"Columns: {len(production.columns)}"
    )

    print("\nSelected participant IDs:")

    for participant in sorted(selected_participants):
        print(f"  - {participant}")

    print("\nShifted features:")

    for feature in acc_features:
        print(f"  - {feature}")

    print(
        "\nWARNING: This is synthetic data generated "
        "from the Train split. It is not real production data."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

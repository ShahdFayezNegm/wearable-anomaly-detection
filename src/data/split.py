
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "wearable_features_labeled.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_FILE = OUTPUT_DIR / "train_features.csv"
VAL_FILE = OUTPUT_DIR / "val_features.csv"
CALIBRATION_FILE = OUTPUT_DIR / "calibration_features.csv"
PROMOTION_HOLDOUT_FILE = (
    OUTPUT_DIR / "promotion_holdout_features.csv"
)
TEST_FILE = OUTPUT_DIR / "test_features.csv"


# ============================================================
# Split configuration
# ============================================================

RANDOM_STATE = 42

EXPECTED_PARTICIPANT_COUNT = 36

TRAIN_COUNT = 20
VAL_COUNT = 3
CALIBRATION_COUNT = 3
PROMOTION_HOLDOUT_COUNT = 4

# Preserve the exact Test participants from Run #21.
FIXED_TEST_PARTICIPANTS = [
    "S10",
    "S14",
    "S18",
    "f09",
    "f14",
    "f18",
]


# ============================================================
# Participant ID handling
# ============================================================

def get_participant_id(session_id: str) -> str:
    """
    Convert session IDs into the underlying participant ID.

    Examples:
        S11_a -> S11
        S11_b -> S11
        f14_a -> f14
        f14_b -> f14
    """

    return re.sub(
        r"_[ab]$",
        "",
        str(session_id).strip(),
    )


# ============================================================
# Load labeled features
# ============================================================

def load_features() -> pd.DataFrame:
    """
    Load the protocol-labeled feature dataset.
    """

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Labeled feature file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["timestamp"],
    )

    required_columns = {
        "timestamp",
        "subject_id",
        "session_type",
        "protocol_stage",
        "is_baseline",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if df["subject_id"].isna().any():
        raise ValueError(
            "subject_id contains missing values."
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            "timestamp contains missing or invalid values."
        )

    return df


# ============================================================
# Add participant ID
# ============================================================

def add_participant_id(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add participant_id derived from subject_id.
    """

    df = df.copy()

    df["participant_id"] = (
        df["subject_id"]
        .astype(str)
        .apply(get_participant_id)
    )

    if df["participant_id"].eq("").any():
        raise ValueError(
            "Empty participant_id detected."
        )

    return df


# ============================================================
# Validate split configuration
# ============================================================

def validate_split_configuration() -> None:
    """
    Validate the expected participant counts.
    """

    total = (
        TRAIN_COUNT
        + VAL_COUNT
        + CALIBRATION_COUNT
        + PROMOTION_HOLDOUT_COUNT
        + len(FIXED_TEST_PARTICIPANTS)
    )

    if total != EXPECTED_PARTICIPANT_COUNT:
        raise ValueError(
            "Split counts do not match "
            f"EXPECTED_PARTICIPANT_COUNT: {total} != "
            f"{EXPECTED_PARTICIPANT_COUNT}"
        )

    if len(set(FIXED_TEST_PARTICIPANTS)) != len(
        FIXED_TEST_PARTICIPANTS
    ):
        raise ValueError(
            "FIXED_TEST_PARTICIPANTS contains duplicates."
        )


# ============================================================
# Split participants
# ============================================================

def split_participants(
    participants: list[str],
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
]:
    """
    Split participants into five independent groups.

    Final Test participants are fixed and preserved.

    Remaining participants:
        Train:              20
        Validation:          3
        Calibration:         3
        Promotion Holdout:   4
    """

    validate_split_configuration()

    participants = sorted(
        set(participants)
    )

    if len(participants) != EXPECTED_PARTICIPANT_COUNT:
        raise ValueError(
            "Unexpected participant count. "
            f"Expected {EXPECTED_PARTICIPANT_COUNT}, "
            f"found {len(participants)}."
        )

    participant_set = set(participants)
    fixed_test_set = set(FIXED_TEST_PARTICIPANTS)

    missing_test = (
        fixed_test_set - participant_set
    )

    if missing_test:
        raise ValueError(
            "Previously established Test participants "
            "are missing from the dataset: "
            f"{sorted(missing_test)}"
        )

    remaining = sorted(
        participant_set - fixed_test_set
    )

    expected_remaining = (
        TRAIN_COUNT
        + VAL_COUNT
        + CALIBRATION_COUNT
        + PROMOTION_HOLDOUT_COUNT
    )

    if len(remaining) != expected_remaining:
        raise ValueError(
            "Unexpected number of remaining participants. "
            f"Expected {expected_remaining}, "
            f"found {len(remaining)}."
        )

    # --------------------------------------------------------
    # 1. TRAIN vs temporary participants
    # --------------------------------------------------------

    train_participants, temporary = train_test_split(
        remaining,
        test_size=(
            VAL_COUNT
            + CALIBRATION_COUNT
            + PROMOTION_HOLDOUT_COUNT
        ),
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------------
    # 2. VALIDATION vs remaining temporary participants
    # --------------------------------------------------------

    val_participants, temporary = train_test_split(
        temporary,
        test_size=(
            CALIBRATION_COUNT
            + PROMOTION_HOLDOUT_COUNT
        ),
        random_state=RANDOM_STATE + 1,
    )

    # --------------------------------------------------------
    # 3. CALIBRATION vs PROMOTION HOLDOUT
    # --------------------------------------------------------

    calibration_participants, promotion_holdout_participants = (
        train_test_split(
            temporary,
            test_size=PROMOTION_HOLDOUT_COUNT,
            random_state=RANDOM_STATE + 2,
        )
    )

    test_participants = FIXED_TEST_PARTICIPANTS.copy()

    return (
        sorted(train_participants),
        sorted(val_participants),
        sorted(calibration_participants),
        sorted(promotion_holdout_participants),
        sorted(test_participants),
    )


# ============================================================
# Verify no participant leakage
# ============================================================

def verify_no_leakage(
    splits: dict[str, list[str]],
) -> None:
    """
    Ensure no participant appears in multiple splits.
    """

    names = list(splits)

    for index, first_name in enumerate(names):
        first_set = set(splits[first_name])

        for second_name in names[index + 1:]:
            second_set = set(splits[second_name])

            overlap = first_set & second_set

            if overlap:
                raise RuntimeError(
                    f"Participant leakage between "
                    f"{first_name} and {second_name}: "
                    f"{sorted(overlap)}"
                )


# ============================================================
# Verify complete participant assignment
# ============================================================

def verify_complete_assignment(
    all_participants: list[str],
    splits: dict[str, list[str]],
) -> None:
    """
    Ensure every participant belongs to exactly one split.
    """

    assigned = []

    for participant_list in splits.values():
        assigned.extend(participant_list)

    if len(assigned) != len(set(assigned)):
        raise RuntimeError(
            "Duplicate participant assignment detected."
        )

    missing = (
        set(all_participants) - set(assigned)
    )

    unexpected = (
        set(assigned) - set(all_participants)
    )

    if missing or unexpected:
        raise RuntimeError(
            "Participant assignment is incomplete. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )


# ============================================================
# Verify session variants stay together
# ============================================================

def verify_session_variants(
    df: pd.DataFrame,
) -> None:
    """
    Verify that session variants map to one participant.
    """

    mapping = (
        df[
            [
                "participant_id",
                "subject_id",
            ]
        ]
        .drop_duplicates()
    )

    for participant_id, group in mapping.groupby(
        "participant_id"
    ):
        for subject_id in group["subject_id"]:
            normalized = get_participant_id(
                subject_id
            )

            if normalized != participant_id:
                raise RuntimeError(
                    f"Invalid participant mapping: "
                    f"{subject_id} -> {participant_id}"
                )


# ============================================================
# Save split
# ============================================================

def save_split(
    df: pd.DataFrame,
    participants: list[str],
    output_file: Path,
) -> None:
    """
    Save all rows belonging to selected participants.
    """

    split_df = df[
        df["participant_id"].isin(participants)
    ].copy()

    split_df = (
        split_df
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

    actual_participants = set(
        split_df["participant_id"].unique()
    )

    expected_participants = set(participants)

    if actual_participants != expected_participants:
        raise RuntimeError(
            f"Saved participant mismatch for {output_file.name}. "
            f"Expected {sorted(expected_participants)}, "
            f"found {sorted(actual_participants)}."
        )

    split_df.to_csv(
        output_file,
        index=False,
    )

    print(
        f"Saved {len(split_df):,} rows -> "
        f"{output_file.name}"
    )


# ============================================================
# Print split summary
# ============================================================

def print_split_summary(
    name: str,
    df: pd.DataFrame,
) -> None:
    """
    Print participant, session, row and baseline statistics.
    """

    print(f"\n{name}")
    print("-" * 55)

    print(
        f"Participants     : "
        f"{df['participant_id'].nunique()}"
    )

    print(
        f"Sessions         : "
        f"{df['subject_id'].nunique()}"
    )

    print(
        f"Rows             : "
        f"{len(df):,}"
    )

    print(
        f"Baseline windows : "
        f"{int(df['is_baseline'].sum()):,}"
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("=" * 70)
    print("Five-way participant-level dataset split")
    print("=" * 70)

    validate_split_configuration()

    # --------------------------------------------------------
    # Load and prepare data
    # --------------------------------------------------------

    df = load_features()
    df = add_participant_id(df)

    verify_session_variants(df)

    participants = sorted(
        df["participant_id"].unique().tolist()
    )

    print(f"\nLoaded rows: {len(df):,}")
    print(f"Total participants: {len(participants)}")

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    (
        train_participants,
        val_participants,
        calibration_participants,
        promotion_holdout_participants,
        test_participants,
    ) = split_participants(participants)

    splits = {
        "TRAIN": train_participants,
        "VALIDATION": val_participants,
        "CALIBRATION": calibration_participants,
        "PROMOTION_HOLDOUT": promotion_holdout_participants,
        "TEST": test_participants,
    }

    # --------------------------------------------------------
    # Verify assignments
    # --------------------------------------------------------

    verify_no_leakage(splits)

    verify_complete_assignment(
        participants,
        splits,
    )

    expected_counts = {
        "TRAIN": TRAIN_COUNT,
        "VALIDATION": VAL_COUNT,
        "CALIBRATION": CALIBRATION_COUNT,
        "PROMOTION_HOLDOUT": PROMOTION_HOLDOUT_COUNT,
        "TEST": len(FIXED_TEST_PARTICIPANTS),
    }

    for name, expected_count in expected_counts.items():
        actual_count = len(splits[name])

        if actual_count != expected_count:
            raise RuntimeError(
                f"{name} participant count mismatch: "
                f"expected {expected_count}, "
                f"found {actual_count}."
            )

    # --------------------------------------------------------
    # Print participant lists
    # --------------------------------------------------------

    for name, participant_list in splits.items():
        print(f"\n{name} participants ({len(participant_list)}):")
        print(participant_list)

    # --------------------------------------------------------
    # Save all splits
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_files = {
        "TRAIN": TRAIN_FILE,
        "VALIDATION": VAL_FILE,
        "CALIBRATION": CALIBRATION_FILE,
        "PROMOTION_HOLDOUT": PROMOTION_HOLDOUT_FILE,
        "TEST": TEST_FILE,
    }

    for name, output_file in output_files.items():
        save_split(
            df,
            splits[name],
            output_file,
        )

    # --------------------------------------------------------
    # Reload and verify saved files
    # --------------------------------------------------------

    reloaded_splits = {}

    for name, output_file in output_files.items():
        split_df = pd.read_csv(output_file)

        reloaded_splits[name] = split_df

        if set(split_df["participant_id"].unique()) != set(
            splits[name]
        ):
            raise RuntimeError(
                f"Reloaded {name} participants do not match "
                "the original assignment."
            )

        print_split_summary(
            name,
            split_df,
        )

    # --------------------------------------------------------
    # Final leakage verification
    # --------------------------------------------------------

    reloaded_participants = {
        name: sorted(
            split_df["participant_id"].unique().tolist()
        )
        for name, split_df in reloaded_splits.items()
    }

    verify_no_leakage(
        reloaded_participants
    )

    verify_complete_assignment(
        participants,
        reloaded_participants,
    )

    if reloaded_participants["TEST"] != sorted(
        FIXED_TEST_PARTICIPANTS
    ):
        raise RuntimeError(
            "Final Test participants changed unexpectedly."
        )

    print("\n" + "=" * 70)
    print("Five-way participant-level split completed.")
    print("No participant leakage detected.")
    print("Original Final Test participants preserved.")
    print("=" * 70)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()

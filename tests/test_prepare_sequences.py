
import numpy as np
import pandas as pd
import pytest

from src.models.prepare_sequences import (
    build_sequences,
    build_baseline_sequences,
)


FEATURE_COLUMNS = ["feature_1"]


def make_dataframe(
    timestamps,
    values=None,
    baseline=None,
    stages=None,
    participants=None,
    subjects=None,
    sessions=None,
):
    """Create a small labeled time-series dataframe."""

    size = len(timestamps)

    if values is None:
        values = list(range(size))

    if baseline is None:
        baseline = [True] * size

    if stages is None:
        stages = ["BASELINE"] * size

    if participants is None:
        participants = ["P01"] * size

    if subjects is None:
        subjects = ["S01"] * size

    if sessions is None:
        sessions = ["STRESS"] * size

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps),
            "participant_id": participants,
            "subject_id": subjects,
            "session_type": sessions,
            "protocol_stage": stages,
            "is_baseline": baseline,
            "feature_1": values,
        }
    )


# ============================================================
# Existing tests
# ============================================================

def test_build_sequences_with_contiguous_windows():
    """Contiguous 10-second windows should form valid sequences."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:30",
        ]
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=3,
    )

    assert sequences.shape == (2, 3, 1)

    np.testing.assert_array_equal(
        sequences[:, :, 0],
        [
            [0, 1, 2],
            [1, 2, 3],
        ],
    )


def test_build_sequences_must_not_cross_time_gaps():
    """A sequence must not cross a gap larger than 10 seconds."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:40",
        ]
    )

    with pytest.raises(
        RuntimeError,
        match="No sequences were created",
    ):
        build_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length=3,
        )


def test_baseline_sequences_must_not_cross_stress_windows():
    """Baseline sequences must not combine windows separated by stress."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:40",
            "2026-01-01 10:00:50",
        ],
        baseline=[
            True,
            True,
            False,
            False,
            True,
            True,
        ],
        stages=[
            "BASELINE",
            "BASELINE",
            "STROOP",
            "STROOP",
            "BASELINE",
            "BASELINE",
        ],
    )

    sequences = build_baseline_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=2,
    )

    assert sequences.shape == (2, 2, 1)

    np.testing.assert_array_equal(
        sequences[:, :, 0],
        [
            [0, 1],
            [4, 5],
        ],
    )


def test_baseline_sequences_must_not_cross_protocol_stages():
    """Different baseline stages must remain separate."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:30",
        ],
        baseline=[
            True,
            True,
            True,
            True,
        ],
        stages=[
            "BASELINE",
            "BASELINE",
            "PRE_PROTOCOL",
            "PRE_PROTOCOL",
        ],
    )

    sequences = build_baseline_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=2,
    )

    assert sequences.shape == (2, 2, 1)

    np.testing.assert_array_equal(
        sequences[:, :, 0],
        [
            [0, 1],
            [2, 3],
        ],
    )


def test_baseline_sequences_must_not_cross_time_gaps():
    """Baseline windows separated by a time gap must remain separate."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:40",
        ]
    )

    with pytest.raises(
        RuntimeError,
        match="No sequences were created",
    ):
        build_baseline_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length=3,
        )


def test_sequences_must_not_cross_sessions():
    """Sequences must not combine rows from different sessions."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:30",
        ]
    )

    df.loc[2:, "subject_id"] = "S02"

    with pytest.raises(
        RuntimeError,
        match="No sequences were created",
    ):
        build_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length=3,
        )


# ============================================================
# Additional tests
# ============================================================

def test_sequences_must_not_cross_participants():
    """Sequences must not combine rows from different participants."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:30",
        ],
        participants=[
            "P01",
            "P01",
            "P02",
            "P02",
        ],
    )

    with pytest.raises(
        RuntimeError,
        match="No sequences were created",
    ):
        build_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length=3,
        )


def test_sequences_preserve_chronological_order():
    """Sequences should be created in chronological order."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:10",
        ],
        values=[
            2,
            0,
            3,
            1,
        ],
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=3,
    )

    assert sequences.shape == (2, 3, 1)

    np.testing.assert_array_equal(
        sequences[:, :, 0],
        [
            [0, 1, 2],
            [1, 2, 3],
        ],
    )


@pytest.mark.parametrize(
    "sequence_length",
    [
        0,
        -1,
    ],
)
def test_sequence_length_must_be_positive(
    sequence_length,
):
    """Invalid sequence lengths must raise ValueError."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
        ]
    )

    with pytest.raises(
        ValueError,
        match="sequence_length must be greater than zero",
    ):
        build_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length,
        )

    with pytest.raises(
        ValueError,
        match="sequence_length must be greater than zero",
    ):
        build_baseline_sequences(
            df,
            FEATURE_COLUMNS,
            sequence_length,
        )

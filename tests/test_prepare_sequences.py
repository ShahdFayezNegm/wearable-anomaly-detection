
import numpy as np
import pandas as pd
import pytest

from src.models.prepare_sequences import (
    build_sequences,
    build_baseline_sequences,
    build_sequence_metadata,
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


def test_sequences_must_not_cross_participants():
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
def test_sequence_length_must_be_positive(sequence_length):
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


# ============================================================
# Sequence metadata alignment tests
# ============================================================

def test_sequence_metadata_matches_sequences_with_time_gaps():
    """Metadata must follow the same time-gap segmentation as sequences."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:40",
        ],
        values=[0, 1, 2, 3],
        stages=[
            "BASELINE",
            "BASELINE",
            "STROOP",
            "STROOP",
        ],
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=2,
    )

    metadata = build_sequence_metadata(
        df,
        sequence_length=2,
    )

    assert len(metadata) == len(sequences) == 2

    assert metadata["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01 10:00:10"),
        pd.Timestamp("2026-01-01 10:00:40"),
    ]

    assert metadata["protocol_stage"].tolist() == [
        "BASELINE",
        "STROOP",
    ]


def test_sequence_metadata_preserves_chronological_order():
    """Metadata endpoints must follow the same sorted order as sequences."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:20",
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:30",
            "2026-01-01 10:00:10",
        ],
        values=[2, 0, 3, 1],
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=3,
    )

    metadata = build_sequence_metadata(
        df,
        sequence_length=3,
    )

    assert len(metadata) == len(sequences) == 2

    assert metadata["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01 10:00:20"),
        pd.Timestamp("2026-01-01 10:00:30"),
    ]


def test_sequence_metadata_must_not_cross_participants():
    """Metadata must remain aligned when multiple participants exist."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
        ],
        participants=[
            "P01",
            "P01",
            "P02",
            "P02",
        ],
        values=[0, 1, 2, 3],
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=2,
    )

    metadata = build_sequence_metadata(
        df,
        sequence_length=2,
    )

    assert len(metadata) == len(sequences) == 2

    assert metadata["participant_id"].tolist() == [
        "P01",
        "P02",
    ]

    assert metadata["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01 10:00:10"),
        pd.Timestamp("2026-01-01 10:00:10"),
    ]


def test_sequence_metadata_must_not_cross_subjects_or_sessions():
    """Metadata must respect the same grouping boundaries as sequences."""

    df = make_dataframe(
        timestamps=[
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:10",
        ],
        subjects=[
            "S01",
            "S01",
            "S02",
            "S02",
        ],
        sessions=[
            "STRESS",
            "STRESS",
            "AEROBIC",
            "AEROBIC",
        ],
    )

    sequences = build_sequences(
        df,
        FEATURE_COLUMNS,
        sequence_length=2,
    )

    metadata = build_sequence_metadata(
        df,
        sequence_length=2,
    )

    assert len(metadata) == len(sequences) == 2

    assert metadata["subject_id"].tolist() == [
        "S01",
        "S02",
    ]

    assert metadata["session_type"].tolist() == [
        "STRESS",
        "AEROBIC",
    ]


@pytest.mark.parametrize(
    "sequence_length",
    [
        0,
        -1,
    ],
)
def test_sequence_metadata_requires_positive_sequence_length(
    sequence_length,
):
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
        build_sequence_metadata(
            df,
            sequence_length,
        )

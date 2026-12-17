
import numpy as np
import pandas as pd

from src.data.preprocess import (
    read_standard_sensor,
    read_acc,
)


START_TIMESTAMP = "2020-01-01 00:00:00"


def test_standard_sensor_preserves_original_sample_positions(
    tmp_path,
):
    file_path = tmp_path / "HR.csv"

    file_path.write_text(
        f"{START_TIMESTAMP}\n"
        "4\n"
        "70\n"
        "72\n"
        "invalid\n"
        "75\n"
        "76\n",
        encoding="utf-8",
    )

    result = read_standard_sensor(
        file_path,
        "HR",
    )

    expected_timestamps = pd.to_datetime(
        [
            "2020-01-01 00:00:00.000",
            "2020-01-01 00:00:00.250",
            "2020-01-01 00:00:00.750",
            "2020-01-01 00:00:01.000",
        ]
    )

    assert result["timestamp"].tolist() == (
        expected_timestamps.tolist()
    )

    assert result["HR"].tolist() == [
        70.0,
        72.0,
        75.0,
        76.0,
    ]


def test_acc_preserves_original_sample_positions(
    tmp_path,
):
    file_path = tmp_path / "ACC.csv"

    file_path.write_text(
        f"{START_TIMESTAMP}\n"
        "2\n"
        "1,2,3\n"
        "4,5,6\n"
        "invalid,row\n"
        "7,8,9\n"
        "10,11,12\n",
        encoding="utf-8",
    )

    result = read_acc(file_path)

    expected_timestamps = pd.to_datetime(
        [
            "2020-01-01 00:00:00.000",
            "2020-01-01 00:00:00.500",
            "2020-01-01 00:00:01.500",
            "2020-01-01 00:00:02.000",
        ]
    )

    assert result["timestamp"].tolist() == (
        expected_timestamps.tolist()
    )

    np.testing.assert_array_equal(
        result[
            ["ACC_X", "ACC_Y", "ACC_Z"]
        ].to_numpy(),
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
        ],
    )

    assert np.isfinite(
        result["ACC_MAG"]
    ).all()


from pathlib import Path

from src.data.validate import validate_session


TIMESTAMP = "2013-06-12 16:18:58"


def create_valid_session(session_path: Path) -> Path:
    session_path.mkdir(parents=True)

    session_files = {
        "ACC.csv": f"{TIMESTAMP}\n32\n0.1,0.2,0.3\n",
        "BVP.csv": f"{TIMESTAMP}\n64\n0.5\n",
        "EDA.csv": f"{TIMESTAMP}\n4\n0.8\n",
        "HR.csv": f"{TIMESTAMP}\n1\n72\n",
        "IBI.csv": f"{TIMESTAMP}\n0.0,0.0\n0.8,0.9\n",
        "TEMP.csv": f"{TIMESTAMP}\n4\n32.5\n",
        "tags.csv": f"{TIMESTAMP}\n",
    }

    for filename, content in session_files.items():
        (session_path / filename).write_text(
            content,
            encoding="utf-8",
        )

    return session_path


def test_valid_session_passes(tmp_path):
    session_path = create_valid_session(tmp_path / "f01")

    result = validate_session(session_path)

    assert result["status"] == "PASS"
    assert result["errors"] == []
    assert result["warnings"] == []


def test_empty_tags_produces_warning(tmp_path):
    session_path = create_valid_session(tmp_path / "f14_a")

    (session_path / "tags.csv").write_text(
        "",
        encoding="utf-8",
    )

    result = validate_session(session_path)

    assert result["status"] == "WARNING"

    assert any(
        "tags.csv: file is empty" in warning
        for warning in result["warnings"]
    )


def test_malformed_ibi_produces_warning(tmp_path):
    session_path = create_valid_session(tmp_path / "S02")

    (session_path / "IBI.csv").write_text(
        f"{TIMESTAMP}\n0.0,0.0\nIBI\n",
        encoding="utf-8",
    )

    result = validate_session(session_path)

    assert result["status"] == "WARNING"

    assert any(
        "IBI.csv" in warning
        and "header-like/non-numeric" in warning
        for warning in result["warnings"]
    )

"""Smoke test: the Streamlit app runs on the synthetic demo without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


def test_app_runs_on_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLKIT_DATA_DIR", str(tmp_path))  # no snapshots: demo
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception
    assert "Synthetic demo" in at.sidebar.radio[0].options
    assert [m.value for m in at.metric[:3]] == ["5,000", "660", "13"]
    assert len(at.get("plotly_chart")) == 8

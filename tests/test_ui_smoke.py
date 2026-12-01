"""Headless Streamlit UI smoke tests across all 5 navigation views."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import NAV_PAGES


def test_streamlit_app_renders_all_five_pages_without_errors(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "ui_smoke.db"
    monkeypatch.setenv("PHARMALEAD_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_PROVIDER", "none")

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=60)
    at.run()
    assert not at.exception

    for page_name in NAV_PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"UI error on page '{page_name}': {at.exception}"

    at.sidebar.radio[0].set_value(NAV_PAGES[0]).run()
    at.button(key="dashboard_add_lead").click().run()
    assert at.sidebar.radio[0].value == "New B2B Lead Intake"
    assert not at.exception

import pytest
from conftest import ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_renders(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "LLM Evaluation Platform"
    assert any("Ollama is not running" in i.value for i in app.info)
    next(s for s in app.selectbox if s.label == "Show").select("Cases where models disagree").run()
    assert not app.exception

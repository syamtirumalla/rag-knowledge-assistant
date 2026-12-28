from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_app_boots_cleanly_offline(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key-for-test")
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    monkeypatch.setenv("DISABLE_MODEL_WARMUP", "1")

    with patch("ingestor.get_indexed_files", return_value={"sample.pdf": 5}):
        at = AppTest.from_file("app.py", default_timeout=10)
        at.run()

    assert not at.exception
    assert any("<b>5</b>" in m.value for m in at.sidebar.markdown)
    assert any("<b>1</b>" in m.value for m in at.sidebar.markdown)


def test_app_renders_missing_api_key_notice(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")

    with patch("ingestor.get_indexed_files", return_value={}):
        at = AppTest.from_file("app.py", default_timeout=10)
        at.run()

    assert not at.exception
    assert any("GROQ_API_KEY" in err.value for err in at.error)

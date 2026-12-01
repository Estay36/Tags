"""Prueba de humo de la app Streamlit (ejecutar con: python -m pytest -q)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_carga_sin_errores():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    assert not at.error
    assert any(m.label.startswith("Creatives KPI") for m in at.metric)


def test_simulador_y_plan():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.toggle[0].set_value(not at.toggle[0].value).run()
    assert not at.exception
    lente = next(r for r in at.radio if r.label == "Lente para optimizar")
    lente.set_value("Predictiva").run()
    assert not at.exception

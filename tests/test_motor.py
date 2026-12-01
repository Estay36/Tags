"""Pruebas del motor Creatives KPIs (ejecutar con: python -m pytest -q)."""

import json
from pathlib import Path

import numpy as np
import pytest

from core.config import PILARES
from core.motor import Contexto, Motor

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def motor():
    return Motor(json.loads((RAIZ / "modelo" / "artefacto_modelo.json").read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def ejemplo():
    return (RAIZ / "ejemplos" / "pieza_ejemplo.json").read_text(encoding="utf-8")


def test_kpis_en_rango(motor, ejemplo):
    pieza = motor.preparar(ejemplo, Contexto())
    assert not pieza.validada.errores
    kpis = motor.creatives_kpis(pieza)
    for p, (lo, hi) in ((p, PILARES[p]["rango"]) for p in PILARES):
        assert lo <= kpis.loc[p, "valor"] <= hi
        assert kpis.loc[p, "li"] <= kpis.loc[p, "valor"] <= kpis.loc[p, "ls"]
        assert 0 <= kpis.loc[p, "prob_umbral"] <= 1


def test_descomposicion_suma_al_valor(motor, ejemplo):
    pieza = motor.preparar(ejemplo, Contexto())
    for p in PILARES:
        base, aportes, ctx = motor.contribuciones(p, pieza)
        assert np.isclose(base + ctx + aportes.sum(), motor._valor(p, pieza.x, pieza.c), atol=1e-6)


def test_json_invalido_y_campos_faltantes(motor, ejemplo):
    assert motor.preparar("{no es json", Contexto()).validada.errores
    datos = json.loads(ejemplo)
    datos.pop("Humor")
    pieza = motor.preparar(datos, Contexto())
    assert any("Humor" in a for a in pieza.validada.advertencias)


def test_implicancias(motor, ejemplo):
    datos = json.loads(ejemplo)
    datos.update(Product_present_first_2s=0, Product_present_first_5s=0, Product_first_appear_second=7)
    pieza = motor.preparar(datos, Contexto())
    nueva = motor.con_cambios(pieza, {"Product_present_first_2s": 1}, Contexto())
    assert nueva.crudo["Product_present_first_5s"] == 1
    assert nueva.crudo["Product_first_appear_second"] <= 1


def test_plan_mejora_no_empeora(motor, ejemplo):
    pieza = motor.preparar(ejemplo, Contexto())
    plan, _ = motor.plan_mejora(pieza, Contexto(), {p: 1.0 for p in PILARES}, max_cambios=3)
    assert (plan.empty or (plan["puntaje"] > 0).all())

"""Parámetros globales del motor Creatives KPIs."""

from __future__ import annotations

PILARES: dict[str, dict] = {
    "Impact": {
        "descripcion": "Capacidad de la pieza de generar recuerdo de marca (puntaje Impact Kantar, índice en torno a 100).",
        "unidad": "pts", "decimales": 1, "rango": (60.0, 140.0),
    },
    "Power": {
        "descripcion": "Potencial de la pieza para construir marca en el largo plazo (índice Power Kantar, 0 a 100).",
        "unidad": "pts", "decimales": 0, "rango": (0.0, 100.0),
    },
    "Message": {
        "descripcion": "Comunicación de los mensajes clave (promedio de los Message Check MS).",
        "unidad": "MS", "decimales": 2, "rango": (1.0, 5.0),
    },
    "Persuasion": {
        "descripcion": "Intención de compra generada por la pieza (Persuasion MS).",
        "unidad": "MS", "decimales": 2, "rango": (1.0, 5.0),
    },
}

ENTRENAMIENTO = {
    "semilla": 2026,
    "k_folds": 5,
    "n_alphas": 50,
    "b_estabilidad": 500,
    "repeticiones_cv": 5,
    "min_piezas_tag": 8,
    "umbral_colinealidad": 0.95,
    "min_piezas_marca": 7,
    "umbral_estabilidad": 0.60,
    "umbral_secundario": 0.40,
}

NIVELES_EVIDENCIA = {
    1: "Robusto",
    2: "Estable",
    3: "Significativo",
    4: "Secundario",
    9: "Sin evidencia",
}

# Paleta (azul = efecto positivo, rojo = negativo, gris = neutro); series en orden fijo
COLOR_POS = "#257de0"
COLOR_NEG = "#ec4647"
COLOR_NEUTRO = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"]
TINTA = "#191919"
TINTA_2 = "#666666"
GRILLA = "#e7e7e7"
EJE = "#c2c2c2"
AZUL_CORPORATIVO = "#1F4E79"

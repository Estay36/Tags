"""Limpieza y codificación de tags creativos.

El mismo código transforma el histórico (entrenamiento) y la pieza que se analiza en la app,
para que ambas queden en el mismo espacio de variables.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .taxonomia import CAMPOS_CONTEXTO, CAMPOS_NO_MODELADOS, CAMPOS_TEXTO_LIBRE

REEMPLAZOS_NIVEL = {"positiva": "positive"}
NIVEL_AUSENTE = "ninguno"


def normalizar_clave(clave: object) -> str:
    """'Real_ human_present' -> 'Real_human_present'; colapsa espacios."""
    return re.sub(r"\s+", " ", str(clave)).strip().replace("_ ", "_")


def normalizar_nivel(valor: object) -> object:
    """Normaliza un valor categórico (minúsculas, espacios, relación de aspecto leída como hora)."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return np.nan
    if isinstance(valor, (dt.time, dt.datetime)):
        return f"{valor.hour}:{valor.minute}"
    texto = re.sub(r"\s+", " ", str(valor).strip().lower()).replace("_ ", "_")
    if texto in {"", "nan", "null", "none_value"}:
        return np.nan
    return REEMPLAZOS_NIVEL.get(texto, texto)


def normalizar_marca(marca: object) -> str:
    """Unifica la escritura de marcas entre fuentes (Kantar, Studio AI, JSON)."""
    m = re.sub(r"\s+", " ", str(marca)).strip().lower()
    equivalencias = {
        "cerveza austral": "Austral", "austral": "Austral", "escudo": "Escudo", "cristal": "Cristal",
        "heineken": "Heineken", "royal guard": "Royal Guard", "sol": "Sol", "patagonia": "Patagonia",
        "cerveza patagonia": "Patagonia", "kunstmann": "Kunstmann", "cerveza stones": "Stones",
        "stones": "Stones", "coors original": "Coors", "coors": "Coors", "quilmes": "Quilmes",
    }
    return equivalencias.get(m, str(marca).strip().title())


@dataclass
class EsquemaTags:
    """Tipos de cada tag y valores de referencia del histórico."""

    binarios: list[str] = field(default_factory=list)
    continuos: dict[str, float] = field(default_factory=dict)      # tag -> mediana histórica
    categoricos: dict[str, list[str]] = field(default_factory=dict)  # tag -> niveles observados

    def a_dict(self) -> dict:
        return {"binarios": self.binarios, "continuos": self.continuos, "categoricos": self.categoricos}

    @classmethod
    def desde_dict(cls, d: dict) -> "EsquemaTags":
        return cls(binarios=list(d["binarios"]), continuos=dict(d["continuos"]),
                   categoricos={k: list(v) for k, v in d["categoricos"].items()})

    @property
    def campos(self) -> list[str]:
        return self.binarios + list(self.continuos) + list(self.categoricos)

    @property
    def columnas_expandidas(self) -> list[str]:
        cols = self.binarios + list(self.continuos)
        for campo, niveles in self.categoricos.items():
            cols += [f"{campo}={n}" for n in niveles]
        return cols


def limpiar_tabla_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nombres de columnas y valores categóricos de una tabla de tags (una fila por pieza)."""
    df = tags.copy()
    df.columns = [normalizar_clave(c) for c in df.columns]
    for c in df.columns:
        if c in ("Job ID",):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(normalizar_nivel)
    return df


def construir_esquema(tags_limpios: pd.DataFrame) -> EsquemaTags:
    """Deduce el tipo de cada tag a partir del histórico."""
    excluir = set(CAMPOS_CONTEXTO + CAMPOS_TEXTO_LIBRE + CAMPOS_NO_MODELADOS + ["Job ID"])
    esquema = EsquemaTags()
    for c in tags_limpios.columns:
        if c in excluir:
            continue
        s = tags_limpios[c]
        if pd.api.types.is_numeric_dtype(s):
            valores = set(s.dropna().unique())
            if valores <= {0, 1}:
                esquema.binarios.append(c)
            else:
                esquema.continuos[c] = float(s.median())
        else:
            niveles = sorted(set(s.fillna(NIVEL_AUSENTE).astype(str)))
            esquema.categoricos[c] = niveles
    return esquema


def expandir(tags_limpios: pd.DataFrame, esquema: EsquemaTags) -> pd.DataFrame:
    """Matriz numérica (indicadoras para categóricos) alineada con el esquema."""
    idx = tags_limpios.index
    cols: dict[str, pd.Series] = {}
    for c in esquema.binarios:
        cols[c] = (pd.to_numeric(tags_limpios[c], errors="coerce").fillna(0).clip(0, 1)
                   if c in tags_limpios else pd.Series(0.0, index=idx))
    for c, mediana in esquema.continuos.items():
        cols[c] = (pd.to_numeric(tags_limpios[c], errors="coerce").fillna(mediana)
                   if c in tags_limpios else pd.Series(mediana, index=idx))
    for c, niveles in esquema.categoricos.items():
        serie = (tags_limpios[c].fillna(NIVEL_AUSENTE).astype(str) if c in tags_limpios
                 else pd.Series(NIVEL_AUSENTE, index=idx))
        for n in niveles:
            cols[f"{c}={n}"] = (serie == n).astype(float)
    return pd.DataFrame(cols, index=idx).astype(float)


@dataclass
class PiezaValidada:
    crudo: dict            # valores limpios por campo (para composición)
    marca: str
    duracion: float
    advertencias: list[str]
    errores: list[str]


def validar_pieza(entrada: dict | str, esquema: EsquemaTags) -> PiezaValidada:
    """Valida y limpia el JSON de una pieza. Devuelve advertencias en lugar de fallar cuando es posible."""
    advertencias: list[str] = []
    errores: list[str] = []
    if isinstance(entrada, str):
        try:
            entrada = json.loads(entrada)
        except json.JSONDecodeError as exc:
            return PiezaValidada({}, "", np.nan, [], [f"El texto no es un JSON válido: {exc.msg} (línea {exc.lineno})."])
    if isinstance(entrada, list):
        if not entrada:
            return PiezaValidada({}, "", np.nan, [], ["La lista de piezas está vacía."])
        entrada = entrada[0]
        advertencias.append("Se recibió una lista; se analiza solo la primera pieza.")
    if not isinstance(entrada, dict):
        return PiezaValidada({}, "", np.nan, [], ["El JSON debe ser un objeto con un campo por tag."])

    datos = {normalizar_clave(k): v for k, v in entrada.items()}
    crudo: dict = {}
    for c in esquema.binarios:
        v = datos.get(c)
        if v is None:
            advertencias.append(f"Falta '{c}'; se asume 0 (ausente).")
            crudo[c] = 0
            continue
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            errores.append(f"'{c}' debe ser 0 o 1 (se recibió {v!r}).")
            continue
        if v not in (0, 1):
            advertencias.append(f"'{c}' = {v} fuera de 0/1; se acota.")
            v = int(v > 0)
        crudo[c] = v
    for c, mediana in esquema.continuos.items():
        v = datos.get(c)
        if v is None:
            advertencias.append(f"Falta '{c}'; se usa la mediana histórica ({mediana:g}).")
            crudo[c] = mediana
            continue
        try:
            crudo[c] = float(v)
        except (TypeError, ValueError):
            errores.append(f"'{c}' debe ser numérico (se recibió {v!r}).")
    for c, niveles in esquema.categoricos.items():
        v = normalizar_nivel(datos.get(c))
        v = NIVEL_AUSENTE if (isinstance(v, float) and np.isnan(v)) else str(v)
        if v not in niveles:
            advertencias.append(
                f"'{c}' = '{v}' no aparece en el histórico; el modelo lo trata como un nivel sin efecto estimado.")
        crudo[c] = v

    marca = normalizar_marca(datos.get("Brand", "")) if datos.get("Brand") else ""
    if not marca:
        advertencias.append("Falta 'Brand'; se usa la marca de referencia del modelo.")
    try:
        duracion = float(datos.get("Video_length"))
    except (TypeError, ValueError):
        duracion = np.nan
        advertencias.append("Falta 'Video_length'; se usa la duración mediana del histórico.")
    for c in ("Video_length", "Consumption_reaction", "Celebrity_name", "Holiday_or_event_which"):
        if c in datos:
            crudo[c] = datos[c]
    desconocidos = sorted(set(datos) - set(esquema.campos) - set(CAMPOS_CONTEXTO) - set(CAMPOS_TEXTO_LIBRE)
                          - set(CAMPOS_NO_MODELADOS))
    if desconocidos:
        advertencias.append(f"Campos no reconocidos (se ignoran): {', '.join(desconocidos)}.")
    return PiezaValidada(crudo, marca, duracion, advertencias, errores)

"""Entrenamiento del motor Creatives KPIs a partir de las planillas Kantar y de taggeo.

Produce un artefacto JSON (sin pickle) con todo lo que la app necesita:
modelo lineal por pilar, evidencia estadística por tag, distribución de errores fuera de muestra,
mapeo a percentil Kantar y el histórico de piezas para benchmarks.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import estadistica as est
from .config import ENTRENAMIENTO, PILARES
from .preprocesamiento import (EsquemaTags, construir_esquema, expandir, limpiar_tabla_tags,
                               normalizar_marca)

VERSION_ARTEFACTO = "1.0"


# --------------------------------------------------------------------------- lectura
def _buscar_hoja(fuente, patron: str) -> str:
    hojas = pd.ExcelFile(fuente).sheet_names
    for h in hojas:
        if re.search(patron, h.strip(), flags=re.IGNORECASE):
            return h
    raise ValueError(f"No se encontró una hoja que calce con '{patron}'. Hojas disponibles: {hojas}")


def leer_fuentes(fuente_library, fuente_tags) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lee Library (mean scores), hoja Kantar (Impact, Power) y hoja Studio AI (tags)."""
    library = pd.read_excel(fuente_library, sheet_name=_buscar_hoja(fuente_library, r"^library$"))
    kantar = pd.read_excel(fuente_tags, sheet_name=_buscar_hoja(fuente_tags, r"kantar"))
    tags = pd.read_excel(fuente_tags, sheet_name=_buscar_hoja(fuente_tags, r"(sutido|studio).*ai"))
    return library, kantar, tags


def construir_base(library: pd.DataFrame, kantar: pd.DataFrame) -> pd.DataFrame:
    """Une las métricas Kantar con los mean scores y arma los pilares y sus percentiles Kantar."""
    base = kantar[["Job ID", "Job Number", "Ad Name", "Brand", "Date", "Link Type", "Film Type",
                   "Digital Platform", "Ad Length (Sec)", "Impact", "Power", "Impact Percentile"]].copy()
    ms = ["Message Check 1 MS", "Message Check 2 MS", "Message Check 3 MS"]
    pc = ["Message Check 1 Percentile", "Message Check 2 Percentile", "Message Check 3 Percentile"]
    lib = library[["Job ID", "Persuasion MS", "Persuasion Mean Percentile"] + ms + pc].copy()
    lib["Message"] = lib[ms].mean(axis=1)
    lib["Message Percentile"] = lib[pc].mean(axis=1)
    lib = lib.rename(columns={"Persuasion MS": "Persuasion", "Persuasion Mean Percentile": "Persuasion Percentile"})
    base = base.merge(lib[["Job ID", "Message", "Message Percentile", "Persuasion", "Persuasion Percentile"]],
                      on="Job ID", how="left")
    base["Power Percentile"] = base["Power"]
    base["Brand"] = base["Brand"].map(normalizar_marca)
    base["Fecha"] = pd.to_datetime(base["Date"].astype(str).str[:10], errors="coerce")
    return base


def mapas_percentil(library: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Relación monótona puntaje bruto -> percentil Kantar (regresión isotónica)."""
    ms = ["Message Check 1 MS", "Message Check 2 MS", "Message Check 3 MS"]
    pc = ["Message Check 1 Percentile", "Message Check 2 Percentile", "Message Check 3 Percentile"]
    pares = {
        "Impact": (base["Impact"], base["Impact Percentile"]),
        "Message": (library[ms].mean(axis=1), library[pc].mean(axis=1)),
        "Persuasion": (library["Persuasion MS"], library["Persuasion Mean Percentile"]),
    }
    mapas = {"Power": {"x": [0.0, 100.0], "y": [0.0, 100.0], "identidad": True}}
    for pilar, (x, y) in pares.items():
        ok = x.notna() & y.notna()
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=100).fit(x[ok], y[ok])
        mapas[pilar] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist(), "identidad": False,
                        "n": int(ok.sum())}
    return mapas


# --------------------------------------------------------------------------- controles
def especificar_controles(base: pd.DataFrame, min_marca: int) -> dict:
    conteo = base["Brand"].value_counts()
    marcas = sorted(conteo[conteo >= min_marca].index.tolist())
    referencia = conteo.index[0]
    columnas = [f"marca={m}" for m in marcas if m != referencia] + ["marca=Otras"]
    columnas += ["log_duracion", "film_rough", "plataforma_instagram", "test_no_link", "periodo_2026",
                 "periodo_hasta_2024"]
    return {"marcas_modelo": marcas, "referencia": referencia, "columnas": columnas}


def matriz_controles(marca: pd.Series, duracion: pd.Series, film_rough: pd.Series, instagram: pd.Series,
                     no_link: pd.Series, anio: pd.Series, spec: dict) -> pd.DataFrame:
    """Matriz de controles con el orden fijo de spec['columnas'] (sirve para histórico y para la app)."""
    m = marca.where(marca.isin(spec["marcas_modelo"]), "Otras")
    C = pd.DataFrame(index=marca.index)
    for col in spec["columnas"]:
        if col.startswith("marca="):
            C[col] = (m == col.split("=", 1)[1]).astype(float)
    C["log_duracion"] = np.log(pd.to_numeric(duracion, errors="coerce").clip(lower=1))
    C["film_rough"] = film_rough.astype(float)
    C["plataforma_instagram"] = instagram.astype(float)
    C["test_no_link"] = no_link.astype(float)
    C["periodo_2026"] = (anio >= 2026).astype(float)
    C["periodo_hasta_2024"] = (anio <= 2024).astype(float)
    return C[spec["columnas"]]


# --------------------------------------------------------------------------- modelo por pilar
def _evaluar_oos(X, C, y, grupos, reps: int, k: int, rng) -> dict:
    """R² fuera de muestra (CV agrupada repetida y anidada) para controles, Lasso 1-SE y Lasso mínimo."""
    nombres = ["controles", "lasso_1se", "lasso_min"]
    r2 = {n: [] for n in nombres}
    residuos = {n: [] for n in nombres}
    sst = np.sum((y - y.mean()) ** 2)
    for _ in range(reps):
        pred = {n: np.zeros_like(y) for n in nombres}
        for tr, te in est.particion_grupos(grupos, k, rng):
            A_tr, A_te = est.con_intercepto(C[tr]), est.con_intercepto(C[te])
            g = np.linalg.lstsq(A_tr, y[tr], rcond=None)[0]
            base_te = A_te @ g
            pred["controles"][te] = base_te
            yr_tr = y[tr] - A_tr @ g
            P = np.linalg.lstsq(A_tr, X[tr], rcond=None)[0]
            Xr_tr, Xr_te = X[tr] - A_tr @ P, X[te] - A_te @ P
            cv = est.lasso_cv_agrupado(Xr_tr, yr_tr, grupos[tr], rng, k=k)
            for nombre, alpha in (("lasso_1se", cv["alpha_1se"]), ("lasso_min", cv["alpha_min"])):
                b = est.ajustar_lasso(Xr_tr, yr_tr, alpha)
                pred[nombre][te] = base_te + (Xr_te - Xr_tr.mean(0)) @ b
        for n in nombres:
            r2[n].append(1 - np.sum((y - pred[n]) ** 2) / sst)
            residuos[n].append(y - pred[n])
    return {n: {"r2": float(np.mean(r2[n])), "r2_p10": float(np.quantile(r2[n], 0.1)),
                "r2_p90": float(np.quantile(r2[n], 0.9)), "residuos": np.concatenate(residuos[n])}
            for n in nombres}


def _nivel_evidencia(fila: pd.Series, cfg: dict) -> int:
    if not fila["identificable"]:
        return 9
    estab, p, q = fila["estabilidad"], fila["p"], fila["q"]
    if estab >= cfg["umbral_estabilidad"] and p < 0.05:
        return 1
    if estab >= cfg["umbral_estabilidad"]:
        return 2
    if q < 0.10:
        return 3
    if estab >= cfg["umbral_secundario"] and p < 0.05:
        return 4
    return 9


def entrenar_pilar(pilar: str, base: pd.DataFrame, X_all: pd.DataFrame, C_all: pd.DataFrame, cfg: dict,
                   rng: np.random.Generator) -> dict:
    datos = base.dropna(subset=[pilar]).set_index("Job ID")
    ids = datos.index.intersection(X_all.index).intersection(C_all.index)
    datos = datos.loc[ids]
    Xdf = est.filtrar_tags(X_all.loc[ids], cfg["min_piezas_tag"], cfg["umbral_colinealidad"])
    Cdf = C_all.loc[ids]
    y = datos[pilar].to_numpy(float)
    X, C = Xdf.to_numpy(float), Cdf.to_numpy(float)
    grupos = datos["Job Number"].to_numpy()
    A = est.con_intercepto(C)

    # Selección del modelo de predicción por R² fuera de muestra
    oos = _evaluar_oos(X, C, y, grupos, cfg["repeticiones_cv"], cfg["k_folds"], rng)
    # Parsimonia: el modelo más simple cuyo R² fuera de muestra esté a menos de 0,01 del mejor
    mejor_r2 = max(d["r2"] for d in oos.values())
    elegido = next(n for n in ("controles", "lasso_1se", "lasso_min") if oos[n]["r2"] >= mejor_r2 - 0.01)

    # Ajuste final en toda la muestra
    g_y = np.linalg.lstsq(A, y, rcond=None)[0]
    P = np.linalg.lstsq(A, X, rcond=None)[0]
    yr, Xr = y - A @ g_y, X - A @ P
    cv = est.lasso_cv_agrupado(Xr, yr, grupos, rng, k=cfg["k_folds"], n_alphas=cfg["n_alphas"])
    if elegido == "controles":
        beta = np.zeros(X.shape[1])
        alpha = None
    else:
        alpha = cv["alpha_1se"] if elegido == "lasso_1se" else cv["alpha_min"]
        beta = est.ajustar_lasso(Xr, yr, alpha)
    coef_A = g_y - P @ beta            # modelo lineal equivalente: y = A coef_A + X beta

    # Evidencia por tag (selección por estabilidad + post-double-selection)
    alpha_estab = est.alpha_estable(Xr, yr, grupos, rng, k=cfg["k_folds"])
    freq, signo = est.seleccion_estabilidad(Xr, yr, grupos, alpha_estab, cfg["b_estabilidad"], rng)
    familias = np.array([c.split("=")[0] for c in Xdf.columns])
    pds = [est.post_double_selection(y, X, C, Xr, yr, grupos, j, familias) for j in range(X.shape[1])]
    ev = pd.DataFrame(pds, index=Xdf.columns)
    ev["estabilidad"] = freq
    ev["prop_signo_pos"] = signo
    ev["q"] = est.benjamini_hochberg(ev["p"].to_numpy())
    ev["nivel"] = ev.apply(_nivel_evidencia, axis=1, cfg=cfg)
    es_bin = Xdf.isin([0, 1]).all()
    ev["efecto_std"] = ev["efecto"] * Xdf.std().where(~es_bin, 1.0) / y.std(ddof=1)

    ajustados = A @ coef_A + X @ beta
    return {
        "n": int(len(y)), "n_grupos": int(len(np.unique(grupos))), "features": list(Xdf.columns),
        "modelo_elegido": elegido, "alpha": alpha,
        "intercepto": float(coef_A[0]), "coef_controles": dict(zip(Cdf.columns, map(float, coef_A[1:]))),
        "coef_tags": {c: float(b) for c, b in zip(Xdf.columns, beta) if abs(b) > 1e-12},
        "media_y": float(y.mean()), "sd_y": float(y.std(ddof=1)),
        "r2_in_sample": float(1 - np.sum((y - ajustados) ** 2) / np.sum((y - y.mean()) ** 2)),
        "r2_oos": {n: {k: v for k, v in d.items() if k != "residuos"} for n, d in oos.items()},
        "residuos_oos": np.round(oos[elegido]["residuos"], 5).tolist(),
        "evidencia": [
            {"tag": t, **{k: (None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)))
                          for k, v in fila.items()}}
            for t, fila in ev.iterrows()
        ],
    }


# --------------------------------------------------------------------------- orquestación
def entrenar(fuente_library, fuente_tags, cfg: dict | None = None,
             progreso: Callable[[float, str], None] | None = None) -> dict:
    """Entrena el motor completo y devuelve el artefacto como diccionario serializable a JSON."""
    cfg = {**ENTRENAMIENTO, **(cfg or {})}
    avisar = progreso or (lambda f, m: None)
    rng = np.random.default_rng(cfg["semilla"])

    avisar(0.02, "Leyendo planillas")
    library, kantar, tags_raw = leer_fuentes(fuente_library, fuente_tags)
    base = construir_base(library, kantar)
    tags = limpiar_tabla_tags(tags_raw).drop_duplicates("Job ID").set_index("Job ID")
    tags = tags.loc[tags.index.intersection(base["Job ID"])]
    esquema: EsquemaTags = construir_esquema(tags.reset_index())
    X_all = expandir(tags, esquema)

    b = base.set_index("Job ID").loc[tags.index]
    # Duración oficial Kantar (en la app se usa Video_length del taggeo, que coincide en ±1 s en la mediana)
    duracion = pd.to_numeric(b["Ad Length (Sec)"], errors="coerce").fillna(
        pd.to_numeric(tags.get("Video_length"), errors="coerce"))
    spec = especificar_controles(b.reset_index(), cfg["min_piezas_marca"])
    C_all = matriz_controles(b["Brand"], duracion, b["Film Type"] != "Finished film",
                             b["Digital Platform"] == "Instagram", b["Link Type"] != "Link",
                             b["Fecha"].dt.year, spec)

    pilares = {}
    for i, pilar in enumerate(PILARES):
        avisar(0.08 + 0.8 * i / len(PILARES), f"Modelando {pilar}")
        pilares[pilar] = entrenar_pilar(pilar, base, X_all, C_all, cfg, rng)
    mapas = mapas_percentil(library, base)
    for pilar in pilares:
        pilares[pilar]["mapa_percentil"] = mapas[pilar]

    avisar(0.92, "Armando histórico")
    crudo = tags.drop(columns=[c for c in ("Brand", "Category") if c in tags]).copy()
    historico = {
        "job_id": [int(j) for j in tags.index],
        "job_number": [int(v) for v in b["Job Number"]],
        "ad_name": b["Ad Name"].astype(str).tolist(),
        "marca": b["Brand"].tolist(),
        "fecha": b["Fecha"].dt.strftime("%Y-%m-%d").fillna("").tolist(),
        "kpis": {p: [None if pd.isna(v) else float(v) for v in b[p]] for p in PILARES},
        "percentiles": {p: [None if pd.isna(v) else float(v) for v in b[f"{p} Percentile"]] for p in PILARES},
        "controles": C_all.round(6).values.tolist(),
        "columnas_X": list(X_all.columns),
        "X": X_all.round(4).values.tolist(),
        "crudo": [{k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
                   for k, v in fila.items()} for fila in crudo.to_dict("records")],
    }
    avisar(1.0, "Listo")
    return {
        "version": VERSION_ARTEFACTO,
        "fecha_entrenamiento": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "configuracion": cfg,
        "esquema": esquema.a_dict(),
        "controles": spec,
        "duracion_mediana": float(duracion.median()),
        "pilares": pilares,
        "historico": historico,
    }

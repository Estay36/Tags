"""Rutinas estadísticas: Lasso con controles no penalizados, CV agrupada, estabilidad e inferencia.

Son las mismas del notebook de selección de tags (paso 1), empaquetadas como funciones puras.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, lasso_path

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def con_intercepto(C: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(C)), C])


def residualizar(M: np.ndarray, C: np.ndarray, C_fit: np.ndarray | None = None,
                 M_fit: np.ndarray | None = None) -> np.ndarray:
    """Residuos de M tras regresar en [1, C] (Frisch-Waugh-Lovell). C_fit/M_fit permiten ajustar fuera de muestra."""
    C_fit = C if C_fit is None else C_fit
    M_fit = M if M_fit is None else M_fit
    coef, *_ = np.linalg.lstsq(con_intercepto(C_fit), M_fit, rcond=None)
    return M - con_intercepto(C) @ coef


def particion_grupos(grupos: np.ndarray, k: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold agrupado: todas las piezas de un mismo Job Number caen en el mismo fold."""
    unicos = rng.permutation(np.unique(grupos))
    folds = np.array_split(unicos, k)
    return [(np.where(~np.isin(grupos, f))[0], np.where(np.isin(grupos, f))[0]) for f in folds]


def estandarizar(X: np.ndarray, X_ref: np.ndarray | None = None) -> np.ndarray:
    X_ref = X if X_ref is None else X_ref
    mu, sd = X_ref.mean(0), X_ref.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd


def grilla_alphas(Xs: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    alpha_max = np.max(np.abs(Xs.T @ (y - y.mean()))) / len(y)
    return np.logspace(np.log10(alpha_max), np.log10(alpha_max * 1e-2), n)


def lasso_cv_agrupado(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, rng: np.random.Generator,
                      k: int = 5, n_alphas: int = 50) -> dict:
    """Penalización por CV agrupada. Devuelve alpha mínimo y alpha de la regla de 1 error estándar."""
    Xs = estandarizar(X)
    alphas = grilla_alphas(Xs, y, n_alphas)
    folds = particion_grupos(grupos, k, rng)
    mse = np.zeros((len(alphas), len(folds)))
    for j, (tr, te) in enumerate(folds):
        Xtr, Xte = estandarizar(X[tr]), estandarizar(X[te], X[tr])
        mu = y[tr].mean()
        _, coefs, _ = lasso_path(Xtr, y[tr] - mu, alphas=alphas, max_iter=20000)
        mse[:, j] = np.mean((y[te][:, None] - (Xte @ coefs + mu)) ** 2, axis=0)
    media, se = mse.mean(1), mse.std(1, ddof=1) / np.sqrt(len(folds))
    i_min = int(np.argmin(media))
    i_1se = int(np.where(media <= media[i_min] + se[i_min])[0].min())
    return {"alpha_min": float(alphas[i_min]), "alpha_1se": float(alphas[i_1se]), "alphas": alphas, "mse": media}


def alpha_estable(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, rng: np.random.Generator,
                  repeticiones: int = 10, k: int = 5) -> float:
    """Mediana del alpha mínimo en varias particiones de CV: evita que la estabilidad dependa de una sola partición."""
    return float(np.median([lasso_cv_agrupado(X, y, grupos, rng, k=k)["alpha_min"] for _ in range(repeticiones)]))


def ajustar_lasso(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Coeficientes en la escala original de X (X e y residualizados)."""
    sd = X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    b = Lasso(alpha=alpha, max_iter=50000).fit(estandarizar(X), y - y.mean()).coef_
    return b / sd


def rlasso_seleccion(X: np.ndarray, y: np.ndarray, c: float = 1.1, iteraciones: int = 5) -> np.ndarray:
    """Lasso con penalización plug-in robusta a heterocedasticidad (Belloni et al., 2012)."""
    n, p = X.shape
    if p == 0:
        return np.zeros(0, dtype=bool)
    Xs = estandarizar(X)
    yc = y - y.mean()
    alpha = c * norm.ppf(1 - (0.1 / np.log(n)) / (2 * p)) / np.sqrt(n)
    e = yc.copy()
    sel = np.zeros(p, dtype=bool)
    for _ in range(iteraciones):
        psi = np.sqrt(np.mean((Xs ** 2) * (e[:, None] ** 2), axis=0))
        psi = np.where(psi == 0, 1.0, psi)
        sel = Lasso(alpha=alpha, max_iter=20000).fit(Xs / psi, yc).coef_ != 0
        if sel.any():
            b, *_ = np.linalg.lstsq(Xs[:, sel], yc, rcond=None)
            e = yc - Xs[:, sel] @ b
        else:
            e = yc
    return sel


def seleccion_estabilidad(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, alpha: float, B: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Frecuencia de selección y proporción de signo positivo en B submuestras de la mitad de los grupos."""
    unicos = np.unique(grupos)
    sel = np.zeros(X.shape[1])
    pos = np.zeros(X.shape[1])
    modelo = Lasso(alpha=alpha, max_iter=20000)
    for _ in range(B):
        idx = np.isin(grupos, rng.choice(unicos, size=len(unicos) // 2, replace=False))
        coef = modelo.fit(estandarizar(X[idx]), y[idx] - y[idx].mean()).coef_
        sel += coef != 0
        pos += coef > 0
    signo = np.divide(pos, sel, out=np.full(X.shape[1], np.nan), where=sel > 0)
    return sel / B, signo


def post_double_selection(y, X, C, Xr, yr, grupos, j, familias) -> dict:
    """Efecto del tag j con post-double-selection y errores estándar agrupados por Job Number."""
    otros = np.where(familias != familias[j])[0]
    union = otros[rlasso_seleccion(Xr[:, otros], yr) | rlasso_seleccion(Xr[:, otros], Xr[:, j])]
    base = np.column_stack([np.ones(len(y)), X[:, union], C])
    resid = X[:, j] - base @ np.linalg.lstsq(base, X[:, j], rcond=None)[0]
    r2_d = 1 - resid.var() / X[:, j].var()
    if r2_d > 0.90 or len(union) > len(y) / 4:
        return {"efecto": np.nan, "ee": np.nan, "p": np.nan, "identificable": False}
    dise = np.column_stack([np.ones(len(y)), X[:, j], X[:, union], C])
    _, r = np.linalg.qr(dise)
    indep = np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max()
    indep[1] = True
    fit = sm.OLS(y, dise[:, indep]).fit(cov_type="cluster", cov_kwds={"groups": grupos})
    return {"efecto": float(fit.params[1]), "ee": float(fit.bse[1]), "p": float(fit.pvalues[1]), "identificable": True}


def filtrar_tags(X: pd.DataFrame, min_piezas: int = 8, umbral_corr: float = 0.95) -> pd.DataFrame:
    """Quita tags sin variación, raros (menos de min_piezas con o sin el tag) o casi duplicados."""
    keep = []
    for c in X.columns:
        v = X[c]
        if v.nunique() <= 1:
            continue
        if set(v.unique()) <= {0.0, 1.0} and min(v.sum(), len(v) - v.sum()) < min_piezas:
            continue
        keep.append(c)
    Xk = X[keep]
    corr = Xk.corr().abs()
    eliminar: set[str] = set()
    for i, a in enumerate(corr.columns):
        if a in eliminar:
            continue
        for b in corr.columns[i + 1:]:
            if b not in eliminar and corr.loc[a, b] >= umbral_corr:
                eliminar.add(b)
    return Xk.drop(columns=sorted(eliminar))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """q-valores de Benjamini-Hochberg (ignora NaN)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    orden = np.argsort(pv)
    m = len(pv)
    ajust = pv[orden] * m / np.arange(1, m + 1)
    ajust = np.minimum.accumulate(ajust[::-1])[::-1]
    res = np.empty(m)
    res[orden] = np.clip(ajust, 0, 1)
    q[ok] = res
    return q

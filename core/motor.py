"""Motor de análisis de una pieza: Creatives KPIs, contribuciones, evidencia, simulación,
plan de mejora, composición por categoría y benchmark contra el histórico.

Trabaja solo con el artefacto JSON (no requiere las planillas originales).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import NIVELES_EVIDENCIA, PILARES
from .entrenamiento import matriz_controles
from .preprocesamiento import NIVEL_AUSENTE, EsquemaTags, PiezaValidada, expandir, validar_pieza
from .taxonomia import (CATEGORIAS, IMPLICANCIAS, NO_ACCIONABLES, TAGS_PORCENTAJE, TAGS_SEGUNDOS,
                        categoria_de, etiqueta, etiqueta_nivel)


@dataclass
class Contexto:
    """Condiciones del test que no son parte de la composición creativa."""

    film_rough: bool = False
    instagram: bool = False
    test_no_link: bool = False
    anio: int = 2026


@dataclass
class Pieza:
    validada: PiezaValidada
    crudo: dict
    x: pd.Series      # vector expandido (indicadoras)
    c: pd.Series      # controles


class Motor:
    def __init__(self, artefacto: dict):
        self.art = artefacto
        self.esquema = EsquemaTags.desde_dict(artefacto["esquema"])
        self.spec = artefacto["controles"]
        h = artefacto["historico"]
        self.columnas = h["columnas_X"]
        self.Xh = pd.DataFrame(h["X"], columns=self.columnas)
        self.Ch = pd.DataFrame(h["controles"], columns=self.spec["columnas"])
        self.meta = pd.DataFrame({"job_id": h["job_id"], "job_number": h["job_number"], "ad_name": h["ad_name"],
                                  "marca": h["marca"], "fecha": h["fecha"]})
        self.kpis = pd.DataFrame({p: pd.to_numeric(pd.Series(v), errors="coerce") for p, v in h["kpis"].items()})
        self.percentiles_h = pd.DataFrame({p: pd.to_numeric(pd.Series(v), errors="coerce")
                                           for p, v in h["percentiles"].items()})
        self.crudo_h = pd.DataFrame(h["crudo"])
        for c in self.esquema.categoricos:
            if c in self.crudo_h:
                self.crudo_h[c] = self.crudo_h[c].fillna(NIVEL_AUSENTE).astype(str)
        self.x_media = self.Xh.mean()
        self.c_media = self.Ch.mean()
        self.sd_x = self.Xh.std().replace(0, np.nan)

        self.modelos: dict[str, dict] = {}
        for p, d in artefacto["pilares"].items():
            beta = pd.Series(0.0, index=self.columnas)
            for t, b in d["coef_tags"].items():
                beta[t] = b
            ev = pd.DataFrame(d["evidencia"]).set_index("tag")
            ev["nivel"] = ev["nivel"].astype(int)
            self.modelos[p] = {
                "beta": beta, "delta": pd.Series(d["coef_controles"]), "intercepto": d["intercepto"],
                "residuos": np.asarray(d["residuos_oos"], float), "evidencia": ev, "sd_y": d["sd_y"],
                "media_y": d["media_y"], "mapa": d["mapa_percentil"], "info": d,
            }

    # ------------------------------------------------------------------ construcción de la pieza
    def preparar(self, entrada: dict | str, contexto: Contexto) -> Pieza:
        v = validar_pieza(entrada, self.esquema)
        if v.errores:
            return Pieza(v, {}, pd.Series(dtype=float), pd.Series(dtype=float))
        return self._armar(v, dict(v.crudo), contexto)

    def _armar(self, v: PiezaValidada, crudo: dict, contexto: Contexto) -> Pieza:
        fila = pd.DataFrame([{k: crudo.get(k) for k in self.esquema.campos}])
        x = expandir(fila, self.esquema).iloc[0].reindex(self.columnas).fillna(0.0)
        dur = v.duracion if np.isfinite(v.duracion) else self.art["duracion_mediana"]
        marca = v.marca or self.spec["referencia"]
        c = matriz_controles(pd.Series([marca]), pd.Series([dur]), pd.Series([contexto.film_rough]),
                             pd.Series([contexto.instagram]), pd.Series([contexto.test_no_link]),
                             pd.Series([contexto.anio]), self.spec).iloc[0]
        return Pieza(v, crudo, x, c)

    def con_cambios(self, pieza: Pieza, cambios: dict, contexto: Contexto) -> Pieza:
        """Nueva pieza con cambios en tags crudos (aplica implicancias lógicas)."""
        crudo = dict(pieza.crudo)
        for campo, valor in cambios.items():
            crudo[campo] = valor
            for (t, val), deps in IMPLICANCIAS.items():
                if t == campo and val == valor:
                    for dep, dv in deps.items():
                        if isinstance(dv, tuple) and dv[0] == "max":
                            crudo[dep] = min(float(crudo.get(dep, dv[1])), dv[1])
                        else:
                            crudo[dep] = dv
        return self._armar(pieza.validada, crudo, contexto)

    # ------------------------------------------------------------------ Creatives KPIs
    def _valor(self, p: str, x: pd.Series, c: pd.Series) -> float:
        m = self.modelos[p]
        return float(m["intercepto"] + c.reindex(m["delta"].index).fillna(0) @ m["delta"] + x @ m["beta"])

    def percentil_kantar(self, p: str, valor: float | np.ndarray) -> float | np.ndarray:
        mapa = self.modelos[p]["mapa"]
        return np.interp(valor, mapa["x"], mapa["y"])

    def pct(self, p: str, valor: float) -> float:
        """Puntaje bruto -> percentil Kantar estimado (0 a 100)."""
        lo, hi = PILARES[p]["rango"]
        return float(self.percentil_kantar(p, np.clip(valor, lo, hi)))

    def delta_pct(self, p: str, delta: float, base: float | None = None) -> float:
        """Cambio en puntos de percentil Kantar al sumar 'delta' (escala bruta) a 'base' (por defecto, la media)."""
        base = self.modelos[p]["media_y"] if base is None else base
        return self.pct(p, base + delta) - self.pct(p, base)

    def efecto_pct(self, p: str, tag: str, efecto: float) -> float:
        """Efecto de un tag en puntos de percentil en torno a una pieza típica.

        Binarios: presencia frente a ausencia. Continuos: pasar del p25 al p75 del histórico.
        """
        if pd.isna(efecto):
            return np.nan
        serie = self.Xh[tag]
        if set(serie.unique()) <= {0.0, 1.0}:
            return self.delta_pct(p, efecto)
        rango = float(serie.quantile(0.75) - serie.quantile(0.25))
        return self.delta_pct(p, efecto * rango)

    def delta_evidencia(self, p: str, x: pd.Series, niveles=(1, 2)) -> pd.Series:
        """Aporte de cada tag con evidencia frente a la pieza promedio, usando efectos de post-double-selection."""
        ev = self.modelos[p]["evidencia"]
        ev = ev[ev["nivel"].isin(niveles) & ev["efecto"].notna()]
        return (ev["efecto"] * (x.reindex(ev.index) - self.x_media.reindex(ev.index))).rename("aporte")

    def creatives_kpis(self, pieza: Pieza, umbral_percentil: float = 50.0, cobertura: float = 0.80) -> pd.DataFrame:
        filas = []
        a = (1 - cobertura) / 2
        for p, m in self.modelos.items():
            lo, hi = PILARES[p]["rango"]
            valor = float(np.clip(self._valor(p, pieza.x, pieza.c), lo, hi))
            muestras = np.clip(valor + m["residuos"], lo, hi)
            pk = self.percentil_kantar(p, muestras)
            hist = self.kpis[p].dropna()
            marca = pieza.validada.marca
            hist_marca = self.kpis.loc[self.meta["marca"] == marca, p].dropna()
            info = m["info"]
            r2 = info["r2_oos"][info["modelo_elegido"]]["r2"]
            ev_delta = self.delta_evidencia(p, pieza.x).sum()
            hist_pct = self.percentiles_h[p].dropna()
            pct_marca = self.percentiles_h.loc[self.meta["marca"] == marca, p].dropna()
            senal = ev_delta / m["sd_y"]
            filas.append({
                "pct": float(self.percentil_kantar(p, valor)),
                "pct_li": float(np.quantile(pk, a)), "pct_ls": float(np.quantile(pk, 1 - a)),
                "pct_p10_hist": float(hist_pct.quantile(0.1)), "pct_p50_hist": float(hist_pct.median()),
                "pct_p90_hist": float(hist_pct.quantile(0.9)),
                "pct_media_marca": float(pct_marca.mean()) if len(pct_marca) >= 3 else np.nan,
                "senal_txt": "Favorable" if senal > 0.25 else ("Desfavorable" if senal < -0.25 else "Neutra"),
                "pilar": p, "valor": valor,
                "li": float(np.quantile(muestras, a)), "ls": float(np.quantile(muestras, 1 - a)),
                "percentil_kantar": float(self.percentil_kantar(p, valor)),
                "prob_umbral": float(np.mean(pk >= umbral_percentil)),
                "percentil_historico": float((hist <= valor).mean() * 100),
                "media_historica": float(hist.mean()), "p10_hist": float(hist.quantile(0.1)),
                "p50_hist": float(hist.median()), "p90_hist": float(hist.quantile(0.9)),
                "media_marca": float(hist_marca.mean()) if len(hist_marca) >= 3 else np.nan,
                "n_marca": int(len(hist_marca)),
                "r2_oos": float(r2), "r2_controles": float(info["r2_oos"]["controles"]["r2"]),
                "modelo": info["modelo_elegido"], "usa_tags": bool(info["coef_tags"]),
                "senal_evidencia": float(ev_delta), "senal_evidencia_std": float(ev_delta / m["sd_y"]),
            })
        return pd.DataFrame(filas).set_index("pilar")

    # ------------------------------------------------------------------ contribuciones
    def contribuciones(self, p: str, pieza: Pieza) -> tuple[float, pd.Series, float]:
        """Base (pieza promedio), aportes por tag y aporte de marca y contexto en la lente predictiva."""
        m = self.modelos[p]
        base = float(m["intercepto"] + self.c_media.reindex(m["delta"].index) @ m["delta"] + self.x_media @ m["beta"])
        aportes = m["beta"] * (pieza.x - self.x_media)
        aportes = aportes[aportes.abs() > 1e-9]
        contexto = float((pieza.c.reindex(m["delta"].index) - self.c_media.reindex(m["delta"].index)) @ m["delta"])
        return base, aportes, contexto

    def contribuciones_pct(self, p: str, pieza: Pieza, top: int = 8) -> list[tuple[str, float, str]]:
        """Cascada en puntos de percentil: se acumulan los aportes brutos y cada paso se mide en percentil.

        Devuelve (etiqueta, valor, medida) con medida 'absolute', 'relative' o 'total'.
        """
        base, aportes, ctx = self.contribuciones(p, pieza)
        orden = aportes.reindex(aportes.abs().sort_values(ascending=False).index)
        pasos = [("Marca y contexto", ctx)] + [(etiqueta(t), v) for t, v in orden.head(top).items()]
        resto = float(orden.iloc[top:].sum())
        if abs(resto) > 1e-9:
            pasos.append(("Otros tags", resto))
        acumulado = base
        salida = [("Pieza promedio", self.pct(p, base), "absolute")]
        for nombre, v in pasos:
            salida.append((nombre, self.pct(p, acumulado + v) - self.pct(p, acumulado), "relative"))
            acumulado += v
        salida.append(("Creatives KPI", self.pct(p, acumulado), "total"))
        return salida

    def matriz_categoria_pilar(self, pieza: Pieza, lente: str = "evidencia", unidad: str = "pct") -> pd.DataFrame:
        """Aporte agregado por categoría y pilar frente a una pieza promedio (puntos de percentil o DE)."""
        out = {}
        for p, m in self.modelos.items():
            if lente == "predictiva":
                aportes = m["beta"] * (pieza.x - self.x_media)
            else:
                aportes = self.delta_evidencia(p, pieza.x, niveles=(1, 2, 3, 4))
            por_cat = aportes.groupby([categoria_de(t) for t in aportes.index]).sum()
            out[p] = (por_cat.map(lambda v, p=p: self.delta_pct(p, v)) if unidad == "pct" else por_cat / m["sd_y"])
        df = pd.DataFrame(out).reindex(list(CATEGORIAS)).fillna(0.0)
        return df

    # ------------------------------------------------------------------ evidencia y alertas
    def tabla_evidencia(self, p: str, pieza: Pieza | None = None, max_nivel: int = 4) -> pd.DataFrame:
        ev = self.modelos[p]["evidencia"].copy()
        ev = ev[ev["nivel"] <= max_nivel].sort_values(["nivel", "estabilidad"], ascending=[True, False])
        ev["etiqueta"] = [etiqueta(t) for t in ev.index]
        ev["categoria"] = [categoria_de(t) for t in ev.index]
        ev["nivel_txt"] = ev["nivel"].map(NIVELES_EVIDENCIA)
        if pieza is not None:
            ev["valor_pieza"] = pieza.x.reindex(ev.index)
        return ev

    def alertas(self, pieza: Pieza, max_nivel: int = 2) -> pd.DataFrame:
        """Tags con evidencia donde la pieza está del lado desfavorable (alerta) o favorable (fortaleza)."""
        filas = []
        for p in self.modelos:
            ev = self.tabla_evidencia(p, pieza, max_nivel)
            for t, f in ev.iterrows():
                if pd.isna(f["efecto"]) or ("Product_dominant_color" in t) or ("New_launch_type" in t):
                    continue
                x = pieza.x.get(t, np.nan)
                binario = set(self.Xh[t].unique()) <= {0.0, 1.0}
                if binario:
                    favorable = (x == 1) == (f["efecto"] > 0)
                    detalle = "presente" if x == 1 else "ausente"
                else:
                    q25, q75 = self.Xh[t].quantile([0.25, 0.75])
                    if q25 <= x <= q75:
                        continue
                    favorable = (x > q75) == (f["efecto"] > 0)
                    detalle = f"{x:g} ({'sobre p75' if x > q75 else 'bajo p25'} del histórico)"
                filas.append({"pilar": p, "tag": t, "etiqueta": etiqueta(t), "estado": detalle,
                              "tipo": "Fortaleza" if favorable else "Alerta", "nivel": NIVELES_EVIDENCIA[int(f["nivel"])],
                              "efecto": f["efecto"], "efecto_std": f["efecto_std"],
                              "efecto_pct": self.efecto_pct(p, t, f["efecto"]), "continuo": not binario})
        df = pd.DataFrame(filas)
        if df.empty:
            return df
        df["peso"] = df["efecto_std"].abs()
        return df.sort_values(["tipo", "peso"], ascending=[True, False])

    # ------------------------------------------------------------------ simulación y plan de mejora
    def impacto_cambio(self, pieza: Pieza, nueva: Pieza, niveles=(1, 2)) -> pd.DataFrame:
        filas = []
        for p, m in self.modelos.items():
            d_pred = self._valor(p, nueva.x, nueva.c) - self._valor(p, pieza.x, pieza.c)
            d_ev = float(self.delta_evidencia(p, nueva.x, niveles).sum() - self.delta_evidencia(p, pieza.x, niveles).sum())
            v0 = self._valor(p, pieza.x, pieza.c)
            filas.append({"pilar": p, "delta_predictivo": d_pred, "delta_evidencia": d_ev,
                          "delta_predictivo_std": d_pred / m["sd_y"], "delta_evidencia_std": d_ev / m["sd_y"],
                          "delta_predictivo_pct": self.delta_pct(p, d_pred, v0),
                          "delta_evidencia_pct": self.delta_pct(p, d_ev, v0)})
        return pd.DataFrame(filas).set_index("pilar")

    def _opciones(self, pieza: Pieza, campo: str) -> list:
        actual = pieza.crudo.get(campo)
        if campo in self.esquema.binarios:
            return [1 - int(actual or 0)]
        if campo in self.esquema.categoricos:
            return [n for n in self.esquema.categoricos[campo] if n != actual]
        serie = self.crudo_h[campo].astype(float) if campo in self.crudo_h else self.Xh[campo]
        lo, hi = float(serie.quantile(0.10)), float(serie.quantile(0.90))
        if campo in TAGS_SEGUNDOS:
            dur = pieza.validada.duracion if np.isfinite(pieza.validada.duracion) else self.art["duracion_mediana"]
            hi = min(hi, dur)
        if campo in TAGS_PORCENTAJE:
            lo, hi = max(lo, 0.0), min(hi, 100.0)
        return [round(v, 1) for v in (lo, hi) if abs(v - float(actual or 0)) > 1e-9]

    def _campos_elegibles(self, solo_evidencia: bool, pesos: dict, max_nivel: int = 2) -> list[str]:
        campos = [c for c in self.esquema.campos if c not in NO_ACCIONABLES]
        if not solo_evidencia:
            return campos
        con_ev = set()
        for p, m in self.modelos.items():
            if pesos.get(p, 0) <= 0:
                continue
            ev = m["evidencia"]
            con_ev |= {t.split("=")[0] for t in ev.index[(ev["nivel"] <= max_nivel) & ev["efecto"].notna()]}
        return [c for c in campos if c in con_ev]

    def _puntaje(self, imp: pd.DataFrame, pesos: dict, lente: str) -> float:
        col = {"predictiva": ["delta_predictivo_std"], "evidencia": ["delta_evidencia_std"],
               "combinada": ["delta_predictivo_std", "delta_evidencia_std"]}[lente]
        return float(sum(pesos.get(p, 0) * imp.loc[p, col].mean() for p in imp.index))

    def plan_mejora(self, pieza: Pieza, contexto: Contexto, pesos: dict, max_cambios: int = 3,
                    lente: str = "evidencia", solo_evidencia: bool = True,
                    incluir_secundarios: bool = False) -> tuple[pd.DataFrame, Pieza]:
        """Selección codiciosa de cambios (con implicancias lógicas) que maximiza el puntaje ponderado."""
        actual = pieza
        pasos = []
        usados: set[str] = set()
        niveles = (1, 2, 3, 4) if incluir_secundarios else (1, 2)
        elegibles = self._campos_elegibles(solo_evidencia, pesos, max(niveles))
        for _ in range(max_cambios):
            mejor = None
            for campo in elegibles:
                if campo in usados:
                    continue
                for valor in self._opciones(actual, campo):
                    nueva = self.con_cambios(actual, {campo: valor}, contexto)
                    imp = self.impacto_cambio(actual, nueva, niveles)
                    s = self._puntaje(imp, pesos, lente)
                    if mejor is None or s > mejor[0]:
                        mejor = (s, campo, valor, nueva, imp)
            if mejor is None or mejor[0] <= 1e-6:
                break
            s, campo, valor, nueva, imp = mejor
            pasos.append({"paso": len(pasos) + 1, "campo": campo, "etiqueta": etiqueta(campo),
                          "categoria": categoria_de(campo), "desde": self._fmt(campo, actual.crudo.get(campo)),
                          "hacia": self._fmt(campo, valor), "puntaje": s,
                          **{f"Δ {p}": imp.loc[p, "delta_predictivo_pct" if lente == "predictiva" else
                                                  ("delta_evidencia_pct" if lente == "evidencia" else
                                                   ["delta_predictivo_pct", "delta_evidencia_pct"])].mean()
                             for p in imp.index}})
            usados.add(campo)
            actual = nueva
        return pd.DataFrame(pasos), actual

    def _fmt(self, campo: str, valor) -> str:
        if campo in self.esquema.binarios:
            return "Sí" if int(valor or 0) == 1 else "No"
        if campo in self.esquema.categoricos:
            return etiqueta_nivel(valor)
        return f"{float(valor):g}"

    # ------------------------------------------------------------------ composición
    def composicion(self, pieza: Pieza) -> pd.DataFrame:
        """Una fila por tag: valor de la pieza y referencia histórica (total y de la marca)."""
        filas = []
        es_marca = self.meta["marca"] == pieza.validada.marca
        for cat, campos in CATEGORIAS.items():
            for campo in campos:
                if campo not in self.crudo_h.columns:
                    continue
                v = pieza.crudo.get(campo, pieza.validada.crudo.get(campo))
                h = self.crudo_h[campo]
                es_texto = campo in self.esquema.categoricos or not pd.api.types.is_numeric_dtype(h)
                if es_texto and campo not in self.esquema.categoricos:
                    h = h.fillna(NIVEL_AUSENTE).astype(str)
                    v = NIVEL_AUSENTE if v is None else str(v).strip().lower()
                fila = {"categoria": cat, "campo": campo, "etiqueta": etiqueta(campo)}
                if campo in self.esquema.binarios:
                    fila.update(tipo="binario", valor=int(v or 0), texto=self._fmt(campo, v),
                                ref_hist=float(h.mean()), ref_marca=float(h[es_marca].mean()) if es_marca.sum() else np.nan,
                                percentil=np.nan)
                elif es_texto:
                    frec = h.value_counts(normalize=True)
                    fila.update(tipo="categorico", valor=np.nan, texto=etiqueta_nivel(v),
                                ref_hist=float(frec.get(str(v), 0.0)),
                                ref_marca=float((h[es_marca] == str(v)).mean()) if es_marca.sum() else np.nan,
                                percentil=np.nan, moda=etiqueta_nivel(frec.index[0]))
                else:
                    hv = pd.to_numeric(h, errors="coerce")
                    vv = float(v) if v is not None else np.nan
                    fila.update(tipo="continuo", valor=vv, texto=f"{vv:g}", ref_hist=float(hv.median()),
                                ref_marca=float(hv[es_marca].median()) if es_marca.sum() else np.nan,
                                percentil=float((hv <= vv).mean() * 100), p10=float(hv.quantile(0.1)),
                                p90=float(hv.quantile(0.9)))
                filas.append(fila)
        return pd.DataFrame(filas)

    def intensidad_categorias(self, pieza: Pieza) -> pd.DataFrame:
        """Índice 0-100 por categoría: proporción de elementos activos (binarios) y percentil (continuos)."""
        def indice(crudo_df: pd.DataFrame) -> pd.DataFrame:
            res = {}
            for cat, campos in CATEGORIAS.items():
                partes = []
                for campo in campos:
                    if campo in self.esquema.binarios and campo in crudo_df:
                        partes.append(pd.to_numeric(crudo_df[campo], errors="coerce").fillna(0) * 100)
                    elif campo in self.esquema.continuos and campo in crudo_df and campo in self.crudo_h:
                        ref = pd.to_numeric(self.crudo_h[campo], errors="coerce").dropna().sort_values().to_numpy()
                        vals = pd.to_numeric(crudo_df[campo], errors="coerce").to_numpy()
                        partes.append(pd.Series(np.searchsorted(ref, vals, side="right") / len(ref) * 100,
                                                index=crudo_df.index))
                res[cat] = pd.concat(partes, axis=1).mean(axis=1) if partes else np.nan
            return pd.DataFrame(res)

        pieza_df = pd.DataFrame([{k: pieza.crudo.get(k) for k in self.esquema.campos}])
        ind_p = indice(pieza_df).iloc[0]
        ind_h = indice(self.crudo_h)
        es_marca = self.meta["marca"] == pieza.validada.marca
        return pd.DataFrame({
            "pieza": ind_p, "historico": ind_h.mean(),
            "marca": ind_h[es_marca.to_numpy()].mean() if es_marca.sum() >= 3 else np.nan,
            "percentil": [(ind_h[c] <= ind_p[c]).mean() * 100 for c in ind_h.columns],
        })

    def distintivos(self, pieza: Pieza, umbral: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
        comp = self.composicion(pieza)
        b = comp[comp["tipo"] == "binario"]
        raros = b[(b["valor"] == 1) & (b["ref_hist"] <= umbral)].sort_values("ref_hist")
        ausencias = b[(b["valor"] == 0) & (b["ref_hist"] >= 1 - umbral)].sort_values("ref_hist", ascending=False)
        return raros, ausencias

    # ------------------------------------------------------------------ benchmark
    def _z(self, X: pd.DataFrame | pd.Series):
        cols = self.sd_x.dropna().index
        return (X[cols] - self.x_media[cols]) / self.sd_x[cols]

    def vecinos(self, pieza: Pieza, k: int = 5, misma_marca: bool = False) -> pd.DataFrame:
        Zh = self._z(self.Xh)
        zp = self._z(pieza.x)
        dist = np.sqrt(((Zh - zp) ** 2).sum(axis=1))
        df = self.meta.copy()
        df["distancia"] = dist
        df = pd.concat([df, self.percentiles_h], axis=1)
        if misma_marca:
            df = df[df["marca"] == pieza.validada.marca]
        df = df.sort_values("distancia").head(k)
        dmax = np.sqrt(((Zh - Zh.mean()) ** 2).sum(axis=1)).max() * 2
        df["similitud"] = (1 - df["distancia"] / dmax) * 100
        return df

    def tipicidad(self, pieza: Pieza) -> dict:
        Zh = self._z(self.Xh)
        dh = np.sqrt((Zh ** 2).sum(axis=1))
        dp = float(np.sqrt((self._z(pieza.x) ** 2).sum()))
        fuera = []
        for campo in self.esquema.continuos:
            if campo in self.crudo_h:
                h = pd.to_numeric(self.crudo_h[campo], errors="coerce")
                v = pieza.crudo.get(campo)
                if v is not None and (float(v) < h.min() or float(v) > h.max()):
                    fuera.append(f"{etiqueta(campo)} = {float(v):g} (histórico {h.min():g} a {h.max():g})")
        for campo, niveles in self.esquema.categoricos.items():
            if str(pieza.crudo.get(campo)) not in niveles:
                fuera.append(f"{etiqueta(campo)} = {pieza.crudo.get(campo)} (nivel no observado)")
        return {"distancia": dp, "percentil": float((dh <= dp).mean() * 100), "fuera_de_rango": fuera,
                "distancias_hist": dh.to_numpy()}

    def mapa_pca(self, pieza: Pieza) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
        Zh = self._z(self.Xh).fillna(0)
        pca = PCA(n_components=2, random_state=0).fit(Zh)
        coords = pd.DataFrame(pca.transform(Zh), columns=["CP1", "CP2"])
        coords = pd.concat([coords, self.meta, self.percentiles_h], axis=1)
        cp = pca.transform(self._z(pieza.x).fillna(0).to_frame().T)[0]
        cargas = pd.DataFrame(pca.components_.T, index=Zh.columns, columns=["CP1", "CP2"])
        return coords, cp, cargas, pca.explained_variance_ratio_

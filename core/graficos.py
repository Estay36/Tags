"""Figuras Plotly de la app. Cada función recibe datos ya calculados por el motor y devuelve una figura."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import (COLOR_NEG, COLOR_NEUTRO, COLOR_POS, EJE, GRILLA, PILARES, SERIES, TINTA, TINTA_2)

AZUL, NARANJA = SERIES[0], SERIES[1]
DIVERGENTE = [[0.0, COLOR_NEG], [0.5, "#efefef"], [1.0, COLOR_POS]]
SECUENCIAL = [[0.0, "#d6e6fa"], [1.0, "#1757ac"]]


def estilo(fig: go.Figure, alto: int = 380, leyenda: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=alto, separators=",.",
        font=dict(family="Inter, Arial, sans-serif", size=12, color=TINTA),
        margin=dict(l=10, r=10, t=40, b=10), showlegend=leyenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=TINTA_2)),
        hoverlabel=dict(bgcolor="white", font_size=12),
        title_font=dict(size=14, color=TINTA),
    )
    fig.update_xaxes(gridcolor=GRILLA, linecolor=EJE, zerolinecolor=EJE, tickfont=dict(color=TINTA_2))
    fig.update_yaxes(gridcolor=GRILLA, linecolor=EJE, zerolinecolor=EJE, tickfont=dict(color=TINTA_2))
    return fig


def _fmt(v: float, dec: int) -> str:
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------- Creatives KPIs
def bullet_kpis(kpis: pd.DataFrame) -> go.Figure:
    """Posición de cada Creatives KPI frente al histórico (una fila por pilar, con su propia escala)."""
    pilares = list(kpis.index)
    fig = make_subplots(rows=len(pilares), cols=1, vertical_spacing=0.12, subplot_titles=pilares)
    for i, p in enumerate(pilares, start=1):
        k = kpis.loc[p]
        dec = PILARES[p]["decimales"]
        fig.add_trace(go.Bar(x=[k["p90_hist"] - k["p10_hist"]], y=[""], base=[k["p10_hist"]], orientation="h",
                             marker_color="#e9e9e9", width=0.7, name="Rango histórico p10 a p90",
                             showlegend=i == 1, hovertemplate=f"p10 {_fmt(k['p10_hist'], dec)} a p90 {_fmt(k['p90_hist'], dec)}<extra></extra>"),
                      row=i, col=1)
        fig.add_trace(go.Scatter(x=[k["li"], k["ls"]], y=["", ""], mode="lines", line=dict(color=AZUL, width=6),
                                 opacity=0.35, name="Intervalo 80%", showlegend=i == 1,
                                 hovertemplate=f"Intervalo 80%: {_fmt(k['li'], dec)} a {_fmt(k['ls'], dec)}<extra></extra>"),
                      row=i, col=1)
        fig.add_trace(go.Scatter(x=[k["p50_hist"]], y=[""], mode="markers", marker=dict(symbol="line-ns", size=18,
                                 line=dict(width=2, color=TINTA_2)), name="Mediana histórica", showlegend=i == 1,
                                 hovertemplate=f"Mediana histórica {_fmt(k['p50_hist'], dec)}<extra></extra>"), row=i, col=1)
        if pd.notna(k["media_marca"]):
            fig.add_trace(go.Scatter(x=[k["media_marca"]], y=[""], mode="markers", marker=dict(symbol="diamond", size=11,
                                     color=NARANJA, line=dict(width=2, color="white")), name="Promedio de la marca",
                                     showlegend=i == 1, hovertemplate=f"Promedio marca {_fmt(k['media_marca'], dec)}<extra></extra>"),
                          row=i, col=1)
        fig.add_trace(go.Scatter(x=[k["valor"]], y=[""], mode="markers", marker=dict(size=13, color=AZUL,
                                 line=dict(width=2, color="white")), name="Creatives KPI", showlegend=i == 1,
                                 hovertemplate=f"Creatives KPI {_fmt(k['valor'], dec)}<extra></extra>"), row=i, col=1)
    for i, p in enumerate(pilares, start=1):
        k = kpis.loc[p]
        lo = min(k["p10_hist"], k["li"], k["valor"], k["media_marca"] if pd.notna(k["media_marca"]) else np.inf)
        hi = max(k["p90_hist"], k["ls"], k["valor"], k["media_marca"] if pd.notna(k["media_marca"]) else -np.inf)
        pad = (hi - lo) * 0.06
        fig.update_xaxes(range=[lo - pad, hi + pad], row=i, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_layout(barmode="overlay")
    for anot in fig.layout.annotations:
        anot.update(x=0, xanchor="left", font=dict(size=12, color=TINTA))
    fig = estilo(fig, alto=110 * len(pilares) + 90)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0),
                      margin=dict(t=30, b=60))
    return fig


def distribucion_pilar(p: str, valor: float, muestras: np.ndarray, historico: pd.Series) -> go.Figure:
    lo, hi = float(min(historico.min(), muestras.min())), float(max(historico.max(), muestras.max()))
    bins = dict(start=lo, end=hi, size=(hi - lo) / 28 if hi > lo else 1)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=historico, histnorm="probability density", name="Histórico CCU",
                               marker_color=COLOR_NEUTRO, opacity=0.8, xbins=bins,
                               hovertemplate="%{x}<extra>Histórico</extra>"))
    fig.add_trace(go.Histogram(x=muestras, histnorm="probability density", name="Distribución esperada de la pieza",
                               marker_color=AZUL, opacity=0.55, xbins=bins, hovertemplate="%{x}<extra>Pieza</extra>"))
    fig.add_vline(x=valor, line=dict(color=AZUL, width=2))
    fig.update_layout(barmode="overlay", bargap=0.04)
    fig.update_xaxes(title=f"{p} ({PILARES[p]['unidad']})")
    fig.update_yaxes(title="Densidad", showticklabels=False)
    return estilo(fig, alto=320)


def waterfall(p: str, base: float, contexto: float, aportes: pd.Series, etiquetas: dict, top: int = 8) -> go.Figure:
    dec = PILARES[p]["decimales"] + 1
    orden = aportes.reindex(aportes.abs().sort_values(ascending=False).index)
    principales, resto = orden.head(top), orden.iloc[top:].sum()
    x = ["Pieza promedio", "Marca y contexto"] + [etiquetas.get(t, t) for t in principales.index]
    y = [base, contexto] + list(principales.values)
    medidas = ["absolute", "relative"] + ["relative"] * len(principales)
    if abs(resto) > 1e-9:
        x.append("Otros tags")
        y.append(resto)
        medidas.append("relative")
    x.append("Creatives KPI")
    y.append(0)
    medidas.append("total")
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=medidas, x=x, y=y,
        increasing=dict(marker=dict(color=COLOR_POS)), decreasing=dict(marker=dict(color=COLOR_NEG)),
        totals=dict(marker=dict(color="#5a5a5a")), connector=dict(line=dict(color=EJE, width=1)),
        text=[_fmt(v, dec) if m != "total" else "" for v, m in zip(y, medidas)], textposition="outside",
        hovertemplate="%{x}: %{y}<extra></extra>"))
    lo = min(base + min(0, contexto) + aportes.clip(upper=0).sum(), base) * 0.995
    hi = max(base + max(0, contexto) + aportes.clip(lower=0).sum(), base) * 1.005
    fig.update_yaxes(range=[lo, hi], title=f"{p} ({PILARES[p]['unidad']})")
    fig.update_xaxes(tickangle=-30)
    return estilo(fig, alto=420, leyenda=False)


def barras_evidencia(df: pd.DataFrame, titulo_x: str) -> go.Figure:
    """Aportes por tag (lente de evidencia). df: etiqueta, aporte, nivel_txt."""
    d = df.sort_values("aporte")
    colores = [COLOR_POS if v > 0 else COLOR_NEG for v in d["aporte"]]
    opac = [1.0 if n in ("Robusto", "Estable") else 0.45 for n in d["nivel_txt"]]
    fig = go.Figure(go.Bar(x=d["aporte"], y=d["etiqueta"], orientation="h", marker=dict(color=colores, opacity=opac),
                           customdata=d[["nivel_txt"]], hovertemplate="%{y}: %{x:.3f}<br>Evidencia: %{customdata[0]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=EJE, width=1))
    fig.update_xaxes(title=titulo_x)
    return estilo(fig, alto=max(260, 34 * len(d) + 80), leyenda=False)


# ---------------------------------------------------------------- composición
CORTAS = {"Audio y música": "Audio y música", "Marca": "Marca", "Producto": "Producto",
          "Ritual de consumo": "Ritual de consumo", "Mensaje y llamado a la acción": "Mensaje y CTA",
          "Personas y emociones": "Personas", "Escena y ambientación": "Escena", "Formato y estilo": "Formato"}


def radar_categorias(df: pd.DataFrame) -> go.Figure:
    cats = [CORTAS.get(c, c) for c in df.index] + [CORTAS.get(df.index[0], df.index[0])]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=list(df["historico"]) + [df["historico"].iloc[0]], theta=cats, name="Promedio histórico",
                                  line=dict(color=TINTA_2, width=2, dash="dot"), hovertemplate="%{theta}: %{r:.0f}<extra>Histórico</extra>"))
    if df["marca"].notna().all():
        fig.add_trace(go.Scatterpolar(r=list(df["marca"]) + [df["marca"].iloc[0]], theta=cats, name="Promedio de la marca",
                                      line=dict(color=NARANJA, width=2), hovertemplate="%{theta}: %{r:.0f}<extra>Marca</extra>"))
    fig.add_trace(go.Scatterpolar(r=list(df["pieza"]) + [df["pieza"].iloc[0]], theta=cats, name="Pieza", fill="toself",
                                  fillcolor="rgba(37,125,224,0.15)", line=dict(color=AZUL, width=2),
                                  hovertemplate="%{theta}: %{r:.0f}<extra>Pieza</extra>"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor=GRILLA, tickfont=dict(size=9, color=TINTA_2)),
                                 angularaxis=dict(gridcolor=GRILLA, tickfont=dict(size=11))))
    fig = estilo(fig, alto=440)
    fig.update_layout(margin=dict(l=70, r=70, t=90, b=30), legend=dict(y=1.12))
    return fig


def heatmap_categorias(df: pd.DataFrame) -> go.Figure:
    lim = max(0.25, float(np.nanmax(np.abs(df.values))))
    texto = [[("+" if v > 0 else "") + _fmt(v, 2) if abs(v) > 0.005 else "" for v in fila] for fila in df.values]
    fig = go.Figure(go.Heatmap(z=df.values, x=list(df.columns), y=list(df.index), colorscale=DIVERGENTE, zmid=0,
                               zmin=-lim, zmax=lim, text=texto, texttemplate="%{text}", xgap=2, ygap=2,
                               colorbar=dict(title=dict(text="DE", side="right"), thickness=10),
                               hovertemplate="%{y} en %{x}: %{z:.2f} DE<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return estilo(fig, alto=380, leyenda=False)


def dot_binarios(df: pd.DataFrame) -> go.Figure:
    """Tags binarios: prevalencia histórica (eje X) y si la pieza los tiene (relleno)."""
    d = df.sort_values("ref_hist")
    presentes = d["valor"] == 1
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d["ref_hist"] * 100, y=d["etiqueta"], orientation="h", marker_color="#ededed", width=0.6,
                         name="Prevalencia histórica", hovertemplate="%{y}: %{x:.0f}% de las piezas<extra></extra>"))
    if d["ref_marca"].notna().any():
        fig.add_trace(go.Scatter(x=d["ref_marca"] * 100, y=d["etiqueta"], mode="markers", name="Prevalencia en la marca",
                                 marker=dict(symbol="diamond", size=9, color=NARANJA, line=dict(width=1.5, color="white")),
                                 hovertemplate="%{y}: %{x:.0f}% en la marca<extra></extra>"))
    fig.add_trace(go.Scatter(x=d.loc[presentes, "ref_hist"] * 100, y=d.loc[presentes, "etiqueta"], mode="markers",
                             name="Presente en la pieza", marker=dict(size=11, color=AZUL, line=dict(width=2, color="white")),
                             hovertemplate="%{y}: presente<extra></extra>"))
    fig.add_trace(go.Scatter(x=d.loc[~presentes, "ref_hist"] * 100, y=d.loc[~presentes, "etiqueta"], mode="markers",
                             name="Ausente en la pieza", marker=dict(size=10, color="white", line=dict(width=2, color=TINTA_2)),
                             hovertemplate="%{y}: ausente<extra></extra>"))
    fig.update_xaxes(range=[0, 104], title="% de piezas históricas con el elemento", ticksuffix="%")
    fig.update_layout(barmode="overlay")
    return estilo(fig, alto=max(260, 30 * len(d) + 100))


def percentiles_continuos(df: pd.DataFrame) -> go.Figure:
    d = df.sort_values("percentil")
    fig = go.Figure(go.Bar(x=d["percentil"], y=d["etiqueta"], orientation="h", marker_color=AZUL, width=0.55,
                           customdata=np.column_stack([d["texto"], d["ref_hist"], d["p10"], d["p90"]]),
                           hovertemplate="%{y}<br>Pieza: %{customdata[0]}<br>Mediana histórica: %{customdata[1]}"
                                         "<br>p10 a p90: %{customdata[2]} a %{customdata[3]}<br>Percentil: %{x:.0f}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=TINTA_2, width=1, dash="dot"))
    fig.update_xaxes(range=[0, 101], title="Percentil de la pieza en el histórico")
    return estilo(fig, alto=max(200, 36 * len(d) + 90), leyenda=False)


def linea_tiempo(crudo: dict, duracion: float) -> go.Figure:
    """Representación esquemática de la estructura temporal de la pieza."""
    dur = float(duracion) if duracion and np.isfinite(duracion) else 15.0
    g = lambda k, d=0: float(crudo.get(k) if crudo.get(k) is not None else d)
    filas = []
    first = g("Product_first_appear_second", 0)
    filas.append(("Producto en pantalla", first, min(dur, first + g("Duration_of_product_shown")), AZUL))
    filas.append(("Producto protagonista", first, min(dur, first + dur * g("Product_hero_time_proportion") / 100), "#7fb3ee"))
    inicio_marca = 0.0 if g("Brand_present_first_2s") else (2.0 if g("Brand_present_first_5s") else 5.0)
    filas.append(("Marca en pantalla", inicio_marca, min(dur, inicio_marca + dur * g("Brand_screen_time_proportion") / 100), NARANJA))
    filas.append(("Logo protagonista", inicio_marca, min(dur, inicio_marca + dur * g("Brand_logo_hero_time_proportion") / 100), "#f8ab84"))
    filas.append(("Voz", 0.0, dur * g("Total_speaking_time_proportion") / 100, SERIES[3]))
    filas.append(("Naturaleza", 0.0, dur * g("Nature_time_proportion") / 100, SERIES[6]))
    fig = go.Figure()
    for nombre, x0, x1, color in filas:
        fig.add_trace(go.Bar(x=[max(x1 - x0, 0)], y=[nombre], base=[x0], orientation="h", marker_color=color, width=0.55,
                             hovertemplate=f"{nombre}: {_fmt(max(x1 - x0, 0), 1)} s<extra></extra>", showlegend=False))
    fig.add_vrect(x0=0, x1=2, fillcolor="#f2f2f2", line_width=0, layer="below")
    fig.add_vrect(x0=2, x1=min(5, dur), fillcolor="#f8f8f8", line_width=0, layer="below")
    fig.add_annotation(x=1, y=1.0, yref="paper", yanchor="bottom", text="0 a 2 s", showarrow=False,
                       font=dict(size=10, color=TINTA_2))
    fig.add_annotation(x=(2 + min(5, dur)) / 2, y=1.0, yref="paper", yanchor="bottom", text="2 a 5 s",
                       showarrow=False, font=dict(size=10, color=TINTA_2))
    marcas = []
    if str(crudo.get("Brand_front_card", "ninguno")) != "ninguno" or g("Product_front_card"):
        marcas.append((0.0, "Tarjeta inicial"))
    if str(crudo.get("Brand_end_card", "ninguno")) != "ninguno" or g("Product_end_card"):
        marcas.append((dur, "Tarjeta final"))
    for xm, txt in marcas:
        fig.add_vline(x=xm, line=dict(color=TINTA, width=2))
        fig.add_annotation(x=xm, y=1.09, yref="paper", yanchor="bottom", text=txt, showarrow=False,
                           xanchor="left" if xm == 0 else "right", font=dict(size=10, color=TINTA))
    fig.add_trace(go.Scatter(x=[first], y=["Producto en pantalla"], mode="markers", marker=dict(symbol="triangle-right",
                             size=12, color=TINTA), hovertemplate=f"Primera aparición del producto: {_fmt(first, 0)} s<extra></extra>",
                             showlegend=False))
    fig.update_xaxes(range=[-0.3, dur + 0.3], title="Segundos", dtick=max(1, round(dur / 10)))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(barmode="overlay")
    fig = estilo(fig, alto=350, leyenda=False)
    fig.update_layout(margin=dict(t=60))
    return fig


# ---------------------------------------------------------------- simulación y plan
def barras_simulacion(imp: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=imp.index, y=imp["delta_predictivo_std"], name="Lente predictiva", marker_color=AZUL,
                         hovertemplate="%{x}: %{y:+.2f} DE<extra>Predictiva</extra>"))
    fig.add_trace(go.Bar(x=imp.index, y=imp["delta_evidencia_std"], name="Lente de evidencia", marker_color=NARANJA,
                         hovertemplate="%{x}: %{y:+.2f} DE<extra>Evidencia</extra>"))
    fig.add_hline(y=0, line=dict(color=EJE, width=1))
    fig.update_yaxes(title="Cambio esperado (desviaciones estándar del pilar)")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    return estilo(fig, alto=360)


def dumbbell_plan(antes: pd.Series, despues: pd.Series, titulo_x: str) -> go.Figure:
    fig = go.Figure()
    for p in antes.index:
        fig.add_trace(go.Scatter(x=[antes[p], despues[p]], y=[p, p], mode="lines", line=dict(color=EJE, width=3),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=antes.values, y=list(antes.index), mode="markers", name="Pieza actual",
                             marker=dict(size=12, color="white", line=dict(width=2, color=TINTA_2)),
                             hovertemplate="%{y}: %{x:.0f}<extra>Actual</extra>"))
    fig.add_trace(go.Scatter(x=despues.values, y=list(despues.index), mode="markers", name="Con el plan",
                             marker=dict(size=13, color=AZUL, line=dict(width=2, color="white")),
                             hovertemplate="%{y}: %{x:.0f}<extra>Con el plan</extra>"))
    fig.update_xaxes(range=[0, 101], title=titulo_x)
    fig.update_yaxes(autorange="reversed")
    return estilo(fig, alto=300)


# ---------------------------------------------------------------- benchmark
def mapa_pca(coords: pd.DataFrame, cp: np.ndarray, kpi: str, var: np.ndarray, etiqueta_ejes: tuple[str, str]) -> go.Figure:
    d = coords.dropna(subset=[kpi]) if kpi in coords else coords
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["CP1"], y=d["CP2"], mode="markers", name="Piezas históricas",
        marker=dict(size=9, color=d[kpi], colorscale=SECUENCIAL, showscale=True, line=dict(width=1, color="white"),
                    colorbar=dict(title=dict(text=kpi, side="right"), thickness=10)),
        customdata=np.column_stack([d["ad_name"], d["marca"], d[kpi]]),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>" + kpi + ": %{customdata[2]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[cp[0]], y=[cp[1]], mode="markers+text", name="Pieza analizada", text=["Pieza"],
                             textposition="top center", marker=dict(symbol="star", size=20, color=NARANJA,
                                                                     line=dict(width=1.5, color=TINTA)),
                             hovertemplate="Pieza analizada<extra></extra>"))
    fig.update_xaxes(title=f"CP1 ({var[0]:.0%}): {etiqueta_ejes[0]}")
    fig.update_yaxes(title=f"CP2 ({var[1]:.0%}): {etiqueta_ejes[1]}")
    return estilo(fig, alto=520)


def histograma_tipicidad(dist_hist: np.ndarray, dp: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=dist_hist, nbinsx=25, marker_color=COLOR_NEUTRO, name="Piezas históricas",
                                 hovertemplate="Distancia %{x}: %{y} piezas<extra></extra>"))
    fig.add_vline(x=dp, line=dict(color=AZUL, width=2))
    fig.add_annotation(x=dp, y=1, yref="paper", text="Pieza", showarrow=False, yshift=8, font=dict(color=AZUL))
    fig.update_xaxes(title="Distancia al perfil promedio (unidades estandarizadas)")
    fig.update_yaxes(title="Piezas")
    return estilo(fig, alto=280, leyenda=False)

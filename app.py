"""Creatives KPIs: análisis de composición creativa y desempeño esperado en los pilares Kantar.

Ejecutar localmente:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import graficos as gf
from core.config import PILARES
from core.motor import Contexto, Motor
from core.preprocesamiento import normalizar_clave, normalizar_nivel
from core.taxonomia import CATEGORIAS, NO_ACCIONABLES, etiqueta, etiqueta_nivel

RAIZ = Path(__file__).parent
RUTA_ARTEFACTO = RAIZ / "modelo" / "artefacto_modelo.json"
RUTA_EJEMPLO = RAIZ / "ejemplos" / "pieza_ejemplo.json"

st.set_page_config(page_title="Creatives KPIs", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
.kpi {border: 1px solid #e3e3e3; border-radius: 10px; padding: 14px 16px 12px; background: #ffffff; height: 100%;}
.kpi-t {font-size: 0.80rem; font-weight: 600; color: #666; text-transform: uppercase; letter-spacing: .04em;}
.kpi-v {font-size: 2.0rem; font-weight: 700; color: #191919; line-height: 1.15; margin-top: 2px;}
.kpi-v span {font-size: 0.95rem; font-weight: 500; color: #666;}
.kpi-s {font-size: 0.80rem; color: #666; margin-bottom: 8px;}
.kpi-r {display: flex; justify-content: space-between; font-size: 0.86rem; padding: 3px 0; border-top: 1px solid #f1f1f1;}
.kpi-r b {color: #191919;}
.kpi-f {font-size: 0.74rem; color: #777; margin-top: 8px;}
.pill {display: inline-block; font-size: 0.70rem; font-weight: 600; padding: 1px 8px; border-radius: 10px; margin-right: 6px;}
.p-alerta {background: #fde8e8; color: #a32020;}
.p-fortaleza {background: #e5f0fc; color: #1757ac;}
.item {padding: 7px 0; border-bottom: 1px solid #f1f1f1; font-size: 0.88rem;}
.item small {color: #777;}
.nota {font-size: 0.80rem; color: #666;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- utilidades
def fmt(v: float, dec: int = 1, signo: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "s/i"
    s = f"{v:+,.{dec}f}" if signo else f"{v:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def version_codigo() -> str:
    """Huella del código del motor: al actualizar core/*.py se invalida la caché y se crea un motor nuevo."""
    h = hashlib.md5()
    for f in sorted((RAIZ / "core").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


VERSION_CODIGO = version_codigo()


@st.cache_resource(show_spinner=False, max_entries=2)
def cargar_motor(texto_artefacto: str, version: str) -> Motor:
    return Motor(json.loads(texto_artefacto))


def texto_artefacto() -> str:
    if "artefacto_texto" in st.session_state:
        return st.session_state["artefacto_texto"]
    return RUTA_ARTEFACTO.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False, max_entries=32)
def calcular_plan(_motor: Motor, clave: str, entrada: str, ctx: tuple, pesos: tuple, k: int, lente: str,
                  secundarios: bool):
    contexto = Contexto(*ctx)
    pieza = _motor.preparar(entrada, contexto)
    plan, nueva = _motor.plan_mejora(pieza, contexto, dict(pesos), k, lente, True, secundarios)
    return plan, nueva


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.markdown("### Pieza")
    modo = st.radio("Entrada", ["Pegar JSON", "Subir archivo .json"], horizontal=True, label_visibility="collapsed")
    if modo == "Pegar JSON":
        entrada = st.text_area("Tags de la pieza (JSON)", value=RUTA_EJEMPLO.read_text(encoding="utf-8"), height=260)
    else:
        archivo = st.file_uploader("Archivo JSON con los tags", type=["json"])
        entrada = archivo.getvalue().decode("utf-8") if archivo else RUTA_EJEMPLO.read_text(encoding="utf-8")
        if not archivo:
            st.caption("Sin archivo: se muestra la pieza de ejemplo.")

    try:
        _previo = json.loads(entrada)
        _previo = _previo[0] if isinstance(_previo, list) and _previo else _previo
        _previo = {normalizar_clave(k): v for k, v in _previo.items()} if isinstance(_previo, dict) else {}
    except (json.JSONDecodeError, AttributeError):
        _previo = {}
    formato_vertical = str(normalizar_nivel(_previo.get("Aspect_ratio"))) in {"9:16", "4:5", "1:1"}

    st.markdown("### Contexto del test")
    film = st.selectbox("Tipo de film", ["Terminado", "Rough"])
    plataforma = st.selectbox("Plataforma del test", ["YouTube", "Instagram"], index=1 if formato_vertical else 0,
                              help="Por defecto se infiere de la relación de aspecto.")
    tipo_test = st.selectbox("Metodología", ["Link", "LinkNow o Link Express"])
    anio = st.selectbox("Año del test", [2026, 2025, 2024], index=0)
    contexto = Contexto(film_rough=film == "Rough", instagram=plataforma == "Instagram",
                        test_no_link=tipo_test != "Link", anio=int(anio))
    ctx_tuple = (contexto.film_rough, contexto.instagram, contexto.test_no_link, contexto.anio)

    st.markdown("### Parámetros")
    umbral = st.slider("Umbral de percentil Kantar", 10, 90, 50, 5,
                       help="Se informa la probabilidad de que la pieza quede sobre este percentil.")

    with st.expander("Modelo y actualización"):
        try:
            _art = json.loads(texto_artefacto())
            st.caption(f"Entrenado: {_art['fecha_entrenamiento']}  |  {len(_art['historico']['job_id'])} piezas")
        except FileNotFoundError:
            st.error("No se encontró modelo/artefacto_modelo.json.")
        f_lib = st.file_uploader("Base Kantar (hoja Library)", type=["xlsx"], key="lib")
        f_tag = st.file_uploader("Planilla de tags (hojas Kantar y Studio AI)", type=["xlsx"], key="tag")
        if st.button("Reentrenar con estas planillas", disabled=not (f_lib and f_tag), width="stretch"):
            from core.entrenamiento import entrenar
            barra = st.progress(0.0, text="Iniciando")
            try:
                nuevo = entrenar(f_lib, f_tag, progreso=lambda f, m: barra.progress(min(f, 1.0), text=m))
                st.session_state["artefacto_texto"] = json.dumps(nuevo, ensure_ascii=False)
                st.success("Modelo reentrenado para esta sesión.")
            except Exception as exc:  # se informa sin detener la app
                st.error(f"No se pudo reentrenar: {exc}")
        if "artefacto_texto" in st.session_state:
            st.download_button("Descargar artefacto_modelo.json", st.session_state["artefacto_texto"],
                               file_name="artefacto_modelo.json", mime="application/json", width="stretch")
            st.caption("Para dejarlo fijo, reemplaza modelo/artefacto_modelo.json en el repositorio.")

# ---------------------------------------------------------------- preparación
try:
    motor = cargar_motor(texto_artefacto(), VERSION_CODIGO)
except FileNotFoundError:
    st.error("Falta el archivo del modelo (modelo/artefacto_modelo.json). Entrénalo con entrenar_modelo.py o desde la barra lateral.")
    st.stop()

pieza = motor.preparar(entrada, contexto)
if pieza.validada.errores:
    st.error("No se pudo leer la pieza:\n\n" + "\n".join(f"- {e}" for e in pieza.validada.errores))
    st.stop()

kpis = motor.creatives_kpis(pieza, umbral_percentil=umbral)
marca = pieza.validada.marca or motor.spec["referencia"]
dur = pieza.validada.duracion
clave_modelo = json.loads(texto_artefacto())["fecha_entrenamiento"]

st.markdown("## Creatives KPIs")
st.markdown(
    f"<span class='nota'>Marca <b>{marca}</b>  |  Duración {fmt(dur, 0)} s  |  Relación de aspecto "
    f"{pieza.crudo.get('Aspect_ratio', 's/i')}  |  Test {film.lower()} en {plataforma}  |  "
    f"Modelo entrenado con {len(motor.meta)} piezas</span>", unsafe_allow_html=True)
if marca not in motor.spec["marcas_modelo"]:
    st.info(f"La marca '{marca}' tiene pocas piezas en el histórico; el modelo la trata dentro del grupo 'Otras'.")
if pieza.validada.advertencias:
    with st.expander(f"Observaciones sobre los datos de entrada ({len(pieza.validada.advertencias)})"):
        for a in pieza.validada.advertencias:
            st.markdown(f"- {a}")

tabs = st.tabs(["Resumen", "Creatives KPIs", "Composición", "Simulador", "Plan de mejora", "Benchmark", "Metodología"])


# ================================================================ 1. Resumen
with tabs[0]:
    cols = st.columns(4)
    for col, (p, k) in zip(cols, kpis.iterrows()):
        vs_marca = (fmt(k["pct"] - k["pct_media_marca"], 0, signo=True) + " pts"
                    if np.isfinite(k["pct_media_marca"]) else "s/i")
        col.markdown(f"""
<div class="kpi">
  <div class="kpi-t">{p}</div>
  <div class="kpi-v">{fmt(k['pct'], 0)} <span>percentil</span></div>
  <div class="kpi-s">Rango probable (80%): {fmt(k['pct_li'], 0)} a {fmt(k['pct_ls'], 0)}</div>
  <div class="kpi-r"><span>Probabilidad de superar P{umbral}</span><b>{fmt(k['prob_umbral'] * 100, 0)}%</b></div>
  <div class="kpi-r"><span>Frente al promedio de {marca}</span><b>{vs_marca}</b></div>
  <div class="kpi-r"><span>Mediana histórica CCU</span><b>{fmt(k['pct_p50_hist'], 0)}</b></div>
  <div class="kpi-r"><span>Señal de los tags</span><b>{k['senal_txt']}</b></div>
</div>""", unsafe_allow_html=True)
    st.caption("Creatives KPIs: percentil Kantar esperado de cada pilar (0 a 100), dados los tags, la marca y el contexto "
               "del test. La señal de los tags resume si los elementos con respaldo estadístico juegan a favor o en contra "
               "frente a una pieza promedio.")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("#### Posición frente al histórico CCU")
        st.plotly_chart(gf.bullet_kpis(kpis), width="stretch", config={"displayModeBar": False})
    with c2:
        st.markdown("#### Alertas y fortalezas")
        al = motor.alertas(pieza)
        if not al.empty:
            al = al[al["efecto_pct"].abs() >= 1]   # se omiten efectos menores a 1 punto de percentil
        if al.empty:
            st.info("La pieza no activa reglas de evidencia robusta o estable.")
        else:
            html = ""
            for _, a in al.iterrows():
                clase = "p-alerta" if a["tipo"] == "Alerta" else "p-fortaleza"
                efecto = fmt(a["efecto_pct"], 0, True)
                alcance = " al pasar del p25 al p75 del histórico" if a["continuo"] else ""
                html += (f"<div class='item'><span class='pill {clase}'>{a['tipo']}</span><b>{a['etiqueta']}</b> "
                         f"en {a['pilar']}<br><small>La pieza lo tiene {a['estado']}. Efecto estimado{alcance}: "
                         f"{efecto} puntos de percentil (evidencia {a['nivel'].lower()}).</small></div>")
            st.markdown(html, unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Intensidad por categoría")
        inten = motor.intensidad_categorias(pieza)
        st.plotly_chart(gf.radar_categorias(inten), width="stretch", config={"displayModeBar": False})
        st.caption("Índice 0 a 100: proporción de elementos presentes (tags binarios) y percentil histórico (tags "
                   "continuos) dentro de cada categoría.")
    with c4:
        st.markdown("#### Dónde gana y dónde pierde la pieza")
        st.plotly_chart(gf.heatmap_categorias(motor.matriz_categoria_pilar(pieza, "evidencia")),
                        width="stretch", config={"displayModeBar": False})
        st.caption("Aporte de cada categoría a cada pilar frente a una pieza promedio, en puntos de percentil Kantar, según "
                   "los tags con evidencia estadística. Azul suma, rojo resta.")


# ================================================================ 2. Creatives KPIs (detalle)
with tabs[1]:
    p = st.selectbox("Pilar", list(PILARES), key="pilar_detalle")
    k = kpis.loc[p]
    m = motor.modelos[p]
    dec = PILARES[p]["decimales"]
    st.markdown(f"**{p}.** {PILARES[p]['descripcion']}")
    a, b, c, d = st.columns(4)
    a.metric("Creatives KPI (percentil Kantar)", fmt(k["pct"], 0))
    b.metric("Rango probable (80%)", f"{fmt(k['pct_li'], 0)} a {fmt(k['pct_ls'], 0)}")
    c.metric("Posición entre las piezas CCU", f"{fmt(k['percentil_historico'], 0)} de 100")
    d.metric(f"Probabilidad de superar P{umbral}", f"{fmt(k['prob_umbral'] * 100, 0)}%")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Descomposición (lente predictiva)")
        st.plotly_chart(gf.waterfall(p, motor.contribuciones_pct(p, pieza)), width="stretch",
                        config={"displayModeBar": False})
        if not k["usa_tags"]:
            st.caption("En este pilar el modelo validado fuera de muestra no incluye tags: el valor depende de la marca y "
                       "del contexto del test. Usa la lente de evidencia para ver qué tags se asocian al pilar.")
        else:
            st.caption("Cómo se llega desde una pieza promedio al Creatives KPI: aporte de la marca y el contexto, y luego de "
                       "cada tag, en puntos de percentil Kantar.")
    with c2:
        st.markdown("#### Tags con evidencia (lente de evidencia)")
        ev = motor.tabla_evidencia(p, pieza, max_nivel=4)
        ev = ev[ev["efecto"].notna()].copy()
        ev["aporte"] = [motor.delta_pct(p, e * (v - motor.x_media[t]))
                        for t, e, v in zip(ev.index, ev["efecto"], ev["valor_pieza"])]
        if ev.empty:
            st.info("No hay tags con evidencia para este pilar.")
        else:
            st.plotly_chart(gf.barras_evidencia(ev, "Puntos de percentil frente a la pieza promedio"),
                            width="stretch", config={"displayModeBar": False})
            st.caption("Barras sólidas: evidencia robusta o estable; translúcidas: señales secundarias.")

    st.markdown("#### Distribución esperada frente al histórico")
    muestras = motor.percentil_kantar(p, np.clip(k["valor"] + m["residuos"], *PILARES[p]["rango"]))
    st.plotly_chart(gf.distribucion_pilar(p, k["pct"], muestras, motor.percentiles_h[p].dropna()), width="stretch",
                    config={"displayModeBar": False})

    st.markdown("#### Evidencia estadística por tag")
    st.caption("Efecto en puntos de percentil en torno a una pieza típica: para tags de presencia, tenerlo frente a no "
               "tenerlo; para tags numéricos, pasar del p25 al p75 del histórico.")
    tabla = motor.tabla_evidencia(p, pieza, max_nivel=4)
    vista = pd.DataFrame({
        "Tag": tabla["etiqueta"], "Categoría": tabla["categoria"], "Evidencia": tabla["nivel_txt"],
        "Estabilidad": tabla["estabilidad"],
        "Efecto (pts de percentil)": [motor.efecto_pct(p, t, e) for t, e in zip(tabla.index, tabla["efecto"])],
        "p": tabla["p"], "q (FDR)": tabla["q"], "Valor en la pieza": tabla["valor_pieza"],
    })
    st.dataframe(vista, hide_index=True, width="stretch", column_config={
        "Estabilidad": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        "Efecto (pts de percentil)": st.column_config.NumberColumn(format="%+.1f"),
        "p": st.column_config.NumberColumn(format="%.3f"), "q (FDR)": st.column_config.NumberColumn(format="%.3f"),
        "Valor en la pieza": st.column_config.NumberColumn(format="%g")})


# ================================================================ 3. Composición
with tabs[2]:
    st.markdown("#### Estructura temporal de la pieza")
    st.plotly_chart(gf.linea_tiempo(pieza.crudo, dur), width="stretch", config={"displayModeBar": False})
    st.caption("Representación esquemática: el taggeo registra proporciones y algunos hitos (primera aparición, "
               "tarjetas), no la posición exacta de cada elemento en el tiempo.")

    raros, ausencias = motor.distintivos(pieza)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Elementos distintivos")
        st.caption("Presentes en la pieza y en 20% o menos del histórico.")
        if raros.empty:
            st.write("Sin elementos poco frecuentes.")
        for _, r in raros.iterrows():
            st.markdown(f"<div class='item'><b>{r['etiqueta']}</b> <small>({r['categoria']}; "
                        f"{fmt(r['ref_hist'] * 100, 0)}% del histórico)</small></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("#### Ausencias poco habituales")
        st.caption("Ausentes en la pieza y presentes en 80% o más del histórico.")
        if ausencias.empty:
            st.write("Sin ausencias poco habituales.")
        for _, r in ausencias.iterrows():
            st.markdown(f"<div class='item'><b>{r['etiqueta']}</b> <small>({r['categoria']}; "
                        f"{fmt(r['ref_hist'] * 100, 0)}% del histórico)</small></div>", unsafe_allow_html=True)

    st.markdown("#### Detalle por categoría")
    comp = motor.composicion(pieza)
    inten = motor.intensidad_categorias(pieza)
    matriz_ev = motor.matriz_categoria_pilar(pieza, "evidencia")
    sub = st.tabs(list(CATEGORIAS))
    for t, cat in zip(sub, CATEGORIAS):
        with t:
            dc = comp[comp["categoria"] == cat]
            binarios = dc[dc["tipo"] == "binario"]
            continuos = dc[dc["tipo"] == "continuo"]
            categoricos = dc[dc["tipo"] == "categorico"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Elementos presentes", f"{int(binarios['valor'].sum())} de {len(binarios)}")
            m2.metric("Intensidad de la categoría", fmt(inten.loc[cat, "pieza"], 0),
                      f"percentil {fmt(inten.loc[cat, 'percentil'], 0)} del histórico", delta_color="off")
            aporte = matriz_ev.loc[cat]
            m3.markdown("<div style='font-size:0.875rem;margin-bottom:4px'>Aporte a Creatives KPIs (puntos de percentil)</div>"
                        + "".join(f"<div class='kpi-r'><span>{pp}</span><b>{fmt(v, 1, True)}</b></div>"
                                  for pp, v in aporte.items()), unsafe_allow_html=True)
            if not binarios.empty:
                st.plotly_chart(gf.dot_binarios(binarios), width="stretch", config={"displayModeBar": False},
                                key=f"bin_{cat}")
            cc1, cc2 = st.columns([1.2, 1])
            with cc1:
                if not continuos.empty:
                    st.plotly_chart(gf.percentiles_continuos(continuos), width="stretch",
                                    config={"displayModeBar": False}, key=f"cont_{cat}")
            with cc2:
                if not categoricos.empty:
                    st.dataframe(pd.DataFrame({
                        "Tag": categoricos["etiqueta"], "Pieza": categoricos["texto"],
                        "% histórico con ese nivel": categoricos["ref_hist"] * 100,
                        "Nivel más frecuente": categoricos["moda"]}),
                        hide_index=True, width="stretch",
                        column_config={"% histórico con ese nivel": st.column_config.NumberColumn(format="%.0f%%")})


# ================================================================ 4. Simulador
with tabs[3]:
    st.markdown("#### ¿Qué pasa si cambio la pieza?")
    st.caption("Modifica tags y compara el cambio esperado en cada pilar con dos lentes: la predictiva (modelo validado "
               "fuera de muestra) y la de evidencia (efectos robustos y estables, estimados por separado y sumados).")
    ranking: dict[str, float] = {}
    for p_, m_ in motor.modelos.items():
        ev_ = m_["evidencia"]
        for t_, f_ in ev_[(ev_["nivel"] <= 2) & ev_["efecto_std"].notna()].iterrows():
            base_ = t_.split("=")[0]
            if base_ not in NO_ACCIONABLES:
                ranking[base_] = max(ranking.get(base_, 0.0), abs(f_["efecto_std"]))
    por_defecto = sorted(ranking, key=ranking.get, reverse=True)[:6]
    campos = st.multiselect("Tags a modificar", motor.esquema.campos, default=por_defecto, format_func=etiqueta,
                            help="Por defecto se muestran los tags con evidencia robusta o estable de mayor efecto.")
    cambios = {}
    grid = st.columns(3)
    for i, campo in enumerate(campos):
        actual = pieza.crudo.get(campo)
        with grid[i % 3]:
            if campo in motor.esquema.binarios:
                nuevo = st.toggle(etiqueta(campo), value=bool(int(actual or 0)), key=f"sim_{campo}")
                nuevo = int(nuevo)
            elif campo in motor.esquema.categoricos:
                niveles = motor.esquema.categoricos[campo]
                nuevo = st.selectbox(etiqueta(campo), niveles, index=niveles.index(actual) if actual in niveles else 0,
                                     format_func=etiqueta_nivel, key=f"sim_{campo}")
            else:
                h = pd.to_numeric(motor.crudo_h[campo], errors="coerce")
                lo, hi = float(min(h.min(), actual or 0)), float(max(h.max(), actual or 0))
                if campo in {"Duration_of_product_shown", "Product_first_appear_second"} and np.isfinite(dur):
                    hi = max(float(actual or 0), min(hi, dur))
                nuevo = st.slider(etiqueta(campo), lo, hi, float(actual or 0), step=1.0, format="%.0f", key=f"sim_{campo}")
            if nuevo != actual:
                cambios[campo] = nuevo
    if not cambios:
        st.info("Cambia al menos un tag para ver el efecto.")
    else:
        nueva = motor.con_cambios(pieza, cambios, contexto)
        imp = motor.impacto_cambio(pieza, nueva)
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.plotly_chart(gf.barras_simulacion(imp), width="stretch", config={"displayModeBar": False})
        with c2:
            kn = motor.creatives_kpis(nueva, umbral)
            filas = []
            for p_ in PILARES:
                filas.append({"Pilar": p_, "Actual": fmt(kpis.loc[p_, "pct"], 0),
                              "Simulado (predictiva)": fmt(kn.loc[p_, "pct"], 0),
                              "Simulado (evidencia)": fmt(kpis.loc[p_, "pct"] + imp.loc[p_, "delta_evidencia_pct"], 0)})
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
            st.caption("Valores en percentil Kantar.")
            implicados = {k_: v_ for k_, v_ in nueva.crudo.items() if pieza.crudo.get(k_) != v_ and k_ not in cambios}
            if implicados:
                st.caption("Ajustes lógicos aplicados automáticamente: " + ", ".join(
                    f"{etiqueta(k_)} = {motor._fmt(k_, v_)}" for k_, v_ in implicados.items()))


# ================================================================ 5. Plan de mejora
with tabs[4]:
    st.markdown("#### Plan de mejora")
    st.caption("Busca la combinación de cambios que más mejora los pilares, ponderados según su importancia. Cada paso "
               "elige el cambio de mayor ganancia dado lo ya cambiado, respeta implicancias lógicas y rangos observados "
               "en el histórico, y excluye atributos del producto (color, tipo de lanzamiento, variedades) y de formato.")
    cp_ = st.columns(4)
    pesos = {p_: cp_[i].slider(f"Peso {p_}", 0.0, 3.0, 1.0, 0.5, format="%.1f", key=f"peso_{p_}")
             for i, p_ in enumerate(PILARES)}
    o1, o2, o3 = st.columns(3)
    k_cambios = o1.slider("Máximo de cambios", 1, 6, 3)
    lente_txt = o2.radio("Lente para optimizar", ["Evidencia", "Predictiva", "Combinada"], horizontal=True)
    secundarios = o3.checkbox("Incluir señales secundarias", value=False,
                              help="Agrega tags con evidencia menor (estabilidad 0,4 a 0,6 o q < 0,10).")
    lente = lente_txt.lower()
    plan, nueva = calcular_plan(motor, clave_modelo + VERSION_CODIGO, entrada, ctx_tuple, tuple(pesos.items()), k_cambios, lente,
                                secundarios)
    if plan.empty:
        st.success("Con los criterios seleccionados no hay cambios que mejoren el puntaje ponderado.")
    else:
        vista = plan[["paso", "etiqueta", "categoria", "desde", "hacia"] + [f"Δ {p_}" for p_ in PILARES]].rename(
            columns={"paso": "Paso", "etiqueta": "Tag", "categoria": "Categoría", "desde": "Actual", "hacia": "Propuesto"})
        st.dataframe(vista, hide_index=True, width="stretch",
                     column_config={f"Δ {p_}": st.column_config.NumberColumn(format="%+.1f") for p_ in PILARES})
        imp_total = motor.impacto_cambio(pieza, nueva, (1, 2, 3, 4) if secundarios else (1, 2))
        cols_d = {"predictiva": ["delta_predictivo_pct"], "evidencia": ["delta_evidencia_pct"],
                  "combinada": ["delta_predictivo_pct", "delta_evidencia_pct"]}[lente]
        antes = kpis["pct"]
        despues = pd.Series({p_: float(np.clip(kpis.loc[p_, "pct"] + imp_total.loc[p_, cols_d].mean(), 0, 100))
                             for p_ in PILARES})
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.plotly_chart(gf.dumbbell_plan(antes, despues, "Percentil Kantar estimado"), width="stretch",
                            config={"displayModeBar": False})
        with c2:
            st.markdown("**Cómo leer el plan**")
            st.markdown(
                "- Las columnas Δ indican cuántos puntos de percentil Kantar gana o pierde cada pilar en ese paso.\n"
                "- La lente de evidencia usa solo efectos con respaldo estadístico; la predictiva usa el modelo validado "
                "fuera de muestra, que en Power y Message no incluye tags.\n"
                "- Son asociaciones estimadas con piezas históricas de CCU, no efectos causales garantizados: úsalas para "
                "priorizar hipótesis creativas y validarlas en el siguiente test.")


# ================================================================ 6. Benchmark
with tabs[5]:
    tip = motor.tipicidad(pieza)
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown("#### Tipicidad de la composición")
        st.metric("Percentil de distancia al perfil promedio", fmt(tip["percentil"], 0))
        if tip["percentil"] >= 95:
            st.warning("La composición es más inusual que el 95% del histórico: los Creatives KPIs extrapolan y deben "
                       "leerse con más cautela.")
        else:
            st.caption("Valores altos indican una composición poco habitual frente a las piezas con que se entrenó el modelo.")
        if tip["fuera_de_rango"]:
            st.markdown("**Valores fuera del rango histórico**")
            for f_ in tip["fuera_de_rango"]:
                st.markdown(f"- {f_}")
    with c2:
        st.plotly_chart(gf.histograma_tipicidad(tip["distancias_hist"], tip["distancia"]), width="stretch",
                        config={"displayModeBar": False})

    st.markdown("#### Piezas históricas más parecidas")
    v1, v2 = st.columns([1, 3])
    n_vec = v1.slider("Cantidad", 3, 10, 5)
    misma = v1.checkbox(f"Solo {marca}", value=False)
    vec = motor.vecinos(pieza, n_vec, misma)
    with v2:
        st.dataframe(vec[["ad_name", "marca", "fecha", "similitud"] + list(PILARES)].rename(
            columns={"ad_name": "Pieza", "marca": "Marca", "fecha": "Fecha", "similitud": "Similitud"}),
            hide_index=True, width="stretch",
            column_config={"Similitud": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
                           **{p_: st.column_config.NumberColumn(format="%.0f") for p_ in PILARES}})
    comp_vec = pd.DataFrame({
        "Creatives KPI": [fmt(kpis.loc[p_, "pct"], 0) for p_ in PILARES],
        "Resultado real promedio de las piezas parecidas": [fmt(vec[p_].mean(), 0) for p_ in PILARES],
    }, index=list(PILARES))
    st.dataframe(comp_vec.T, width="stretch")
    st.caption("Resultados en percentil Kantar. La similitud se calcula sobre los tags. El promedio de las piezas parecidas "
               "sirve para contrastar el Creatives KPI con casos reales.")

    st.markdown("#### Mapa creativo del histórico")
    kpi_color = st.selectbox("Colorear por", list(PILARES), key="pca_kpi")
    coords, cp, cargas, var = motor.mapa_pca(pieza)

    def describir(eje: str) -> str:
        top = cargas[eje].sort_values()
        pos = ", ".join(etiqueta(t).lower() for t in top.index[-2:][::-1])
        return f"más {pos}"

    st.plotly_chart(gf.mapa_pca(coords, cp, kpi_color, var, (describir("CP1"), describir("CP2"))),
                    width="stretch", config={"displayModeBar": False})
    st.caption("Análisis de componentes principales sobre los tags estandarizados. Cada punto es una pieza histórica; "
               "la estrella es la pieza analizada. Los ejes se describen por los tags con mayor carga positiva.")


# ================================================================ 7. Metodología
with tabs[6]:
    st.markdown("#### Cómo se calculan los Creatives KPIs")
    st.markdown("""
1. **Datos.** Piezas de cerveza testeadas en Kantar Link, cruzadas por Job ID con el taggeo Studio AI. Pilares: puntaje
   Impact, índice Power, promedio de Message Check MS y Persuasion MS.
2. **Controles.** Marca, duración (log), tipo de film, plataforma, metodología y período entran sin penalizar, de modo
   que los tags solo explican la variación que esos factores no explican.
3. **Modelo de predicción.** Lasso sobre los tags con controles, con penalización elegida por validación cruzada
   agrupada por Job Number. Por pilar se elige el modelo más simple cuyo R² fuera de muestra está a menos de 0,01 del
   mejor: solo controles, Lasso con regla de 1 error estándar o Lasso con penalización mínima.
4. **Evidencia por tag.** Selección por estabilidad (500 submuestras de la mitad de los Job Numbers) y efectos por
   post-double-selection con errores estándar agrupados. Niveles: robusto (estabilidad ≥ 0,6 y p < 0,05), estable
   (estabilidad ≥ 0,6), significativo (q < 0,10) y secundario (estabilidad 0,4 a 0,6 y p < 0,05).
5. **Escala.** Los modelos se estiman sobre los puntajes Kantar y se presentan en percentil Kantar (0 a 100), mediante
   una regresión isotónica entre puntaje y percentil observados en la base. Power ya viene en escala 0 a 100.
6. **Incertidumbre.** El intervalo y la probabilidad de superar el umbral usan la distribución de errores fuera de
   muestra.
""")
    filas = []
    for p_, m_ in motor.modelos.items():
        inf = m_["info"]
        filas.append({"Pilar": p_, "Piezas": inf["n"], "Job Numbers": inf["n_grupos"], "Modelo": inf["modelo_elegido"],
                      "R² fuera de muestra": inf["r2_oos"][inf["modelo_elegido"]]["r2"],
                      "R² solo controles": inf["r2_oos"]["controles"]["r2"],
                      "Tags en el modelo": len(inf["coef_tags"]),
                      "Tags con evidencia robusta o estable": int((m_["evidencia"]["nivel"] <= 2).sum())})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch",
                 column_config={"R² fuera de muestra": st.column_config.NumberColumn(format="%.3f"),
                                "R² solo controles": st.column_config.NumberColumn(format="%.3f")})
    st.markdown("""
**Límites.** Los efectos son asociaciones condicionales estimadas con alrededor de 130 piezas, no efectos causales.
Las composiciones muy distintas del histórico (ver Benchmark) extrapolan. Los atributos del producto, como el color del
envase, reflejan la variante anunciada y no se recomiendan como cambios creativos.
""")

import pickle
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "inferencia_df_transformado.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "modelo_final.joblib"
LAG_COLUMNS = [f"unidades_vendidas_lag_{lag}" for lag in range(1, 8)]
COMPETITOR_COLUMNS = ["Amazon", "Decathlon", "Deporvillage"]
SCENARIOS = {
    "Actual (0%)": 0.0,
    "Competencia -5%": -0.05,
    "Competencia +5%": 0.05,
}
DAYS_IN_SPANISH = {
    0: "Lunes",
    1: "Martes",
    2: "Miércoles",
    3: "Jueves",
    4: "Viernes",
    5: "Sábado",
    6: "Domingo",
}


@st.cache_data(show_spinner=False)
def _cargar_datos(ultima_modificacion):
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner=False)
def _cargar_modelo(ultima_modificacion):
    return joblib.load(MODEL_PATH)


def _validar_datos_y_modelo(df, modelo):
    if not hasattr(modelo, "feature_names_in_"):
        raise ValueError("El modelo no expone feature_names_in_; no se pueden validar sus columnas.")

    columnas_modelo = list(modelo.feature_names_in_)
    columnas_requeridas = [
        "fecha",
        "nombre",
        "precio_base",
        "precio_competencia",
        *LAG_COLUMNS,
    ]
    faltantes = [
        columna
        for columna in [*columnas_requeridas, *columnas_modelo]
        if columna not in df.columns
    ]
    if faltantes:
        raise ValueError(f"Faltan columnas necesarias en el CSV: {', '.join(sorted(set(faltantes)))}")

    columnas_media = [
        columna
        for columna in ("unidades_vendidas_ma7", "media_movil_7_dias")
        if columna in columnas_modelo and columna in df.columns
    ]
    if len(columnas_media) != 1:
        raise ValueError(
            "No se encontró una única columna de media móvil compatible con el modelo."
        )

    fechas = pd.to_datetime(df["fecha"], errors="coerce")
    if fechas.isna().any():
        raise ValueError("El CSV contiene fechas vacías o con un formato no válido.")
    if not ((fechas.dt.year == 2025) & (fechas.dt.month == 11)).all():
        raise ValueError("El CSV debe contener únicamente fechas de noviembre de 2025.")
    df["fecha"] = fechas

    return columnas_modelo, columnas_media[0]


def _predecir_escenario(df, modelo, columnas_modelo, columna_media, descuento_pct, ajuste_competencia):
    df = df.sort_values("fecha").reset_index(drop=True).copy()
    fechas_esperadas = pd.date_range("2025-11-01", "2025-11-30", freq="D")
    if len(df) != 30 or not df["fecha"].tolist() == list(fechas_esperadas):
        raise ValueError("El producto seleccionado no tiene exactamente un registro por cada día de noviembre.")

    if (df["precio_base"] <= 0).any():
        raise ValueError("El precio base debe ser mayor que cero para todos los días.")

    factor_competencia = 1 + ajuste_competencia
    canales_disponibles = [
        columna for columna in COMPETITOR_COLUMNS if columna in df.columns
    ]
    if len(canales_disponibles) == len(COMPETITOR_COLUMNS):
        df[canales_disponibles] = df[canales_disponibles] * factor_competencia
        df["precio_competencia"] = df[canales_disponibles].mean(axis=1)
    else:
        df["precio_competencia"] = df["precio_competencia"] * factor_competencia

    if (df["precio_competencia"] <= 0).any() or not np.isfinite(
        df["precio_competencia"].to_numpy(dtype=float)
    ).all():
        raise ValueError("El precio de competencia debe ser positivo y finito.")

    df["precio_venta"] = df["precio_base"] * (1 - descuento_pct / 100)
    df["descuento_porcentaje"] = (
        (df["precio_venta"] - df["precio_base"]) / df["precio_base"] * 100
    )
    df["ratio_precio"] = df["precio_venta"] / df["precio_competencia"]

    estado_lags = df.loc[0, LAG_COLUMNS].to_numpy(dtype=float).tolist()
    if not np.isfinite(estado_lags).all():
        raise ValueError("Los lags iniciales del 1 de noviembre deben tener valores numéricos.")
    if not np.isfinite(float(df.loc[0, columna_media])):
        raise ValueError("La media móvil inicial del 1 de noviembre no tiene un valor válido.")

    predicciones = []
    for indice in range(len(df)):
        if indice > 0:
            for posicion, columna in enumerate(LAG_COLUMNS):
                df.at[indice, columna] = estado_lags[posicion]
            df.at[indice, columna_media] = float(np.mean(estado_lags))

        prediccion = float(
            modelo.predict(df.loc[[indice], columnas_modelo])[0]
        )
        if not np.isfinite(prediccion):
            raise ValueError(f"El modelo produjo una predicción no válida para el día {indice + 1}.")

        prediccion = max(prediccion, 0.0)
        predicciones.append(prediccion)
        estado_lags = [prediccion, *estado_lags[:-1]]

    df["unidades_predichas"] = predicciones
    df["ingresos_proyectados"] = df["unidades_predichas"] * df["precio_venta"]
    df["dia_semana_es"] = df["fecha"].dt.day_of_week.map(DAYS_IN_SPANISH)
    df["descuento_aplicado_pct"] = descuento_pct
    return df


def _formatear_numero(valor, decimales=0):
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _formatear_euros(valor):
    return f"{_formatear_numero(valor, 2)} €"


def _destacar_black_friday(fila):
    if fila["Fecha"].startswith("🛍️"):
        return [
            "background-color: #fff1f0; color: #b42318; font-weight: 700"
        ] * len(fila)
    return [""] * len(fila)


def main():
    st.set_page_config(
        page_title="Predicción de ventas · Noviembre 2025",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 48%, #f5f3ff 100%); }
        [data-testid="stSidebar"] { background: linear-gradient(180deg, #667eea 0%, #764ba2 100%); }
        [data-testid="stSidebar"] * { color: #ffffff; }
        [data-testid="stSidebar"] input { color: #20233a; }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e8e7f2;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 5px 18px rgba(58, 52, 110, 0.07);
        }
        h1, h2, h3 { color: #28234a; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if not DATA_PATH.is_file():
        st.error(f"No se encontró el archivo de inferencia: {DATA_PATH}")
        st.stop()
    if not MODEL_PATH.is_file():
        st.error(f"No se encontró el modelo entrenado: {MODEL_PATH}")
        st.stop()

    try:
        df = _cargar_datos(DATA_PATH.stat().st_mtime_ns)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        st.error(f"No se pudieron cargar los datos de inferencia: {error}")
        st.stop()

    try:
        modelo = _cargar_modelo(MODEL_PATH.stat().st_mtime_ns)
    except (
        OSError,
        EOFError,
        ValueError,
        ImportError,
        AttributeError,
        ModuleNotFoundError,
        pickle.UnpicklingError,
        KeyError,
        TypeError,
    ) as error:
        st.error(f"No se pudo cargar el modelo de predicción: {error}")
        st.stop()

    try:
        columnas_modelo, columna_media = _validar_datos_y_modelo(df, modelo)
    except ValueError as error:
        st.error(f"No se puede iniciar la simulación: {error}")
        st.stop()

    sns.set_theme(style="whitegrid")
    productos = sorted(df["nombre"].dropna().unique().tolist())

    with st.sidebar:
        st.title("🎛️ Controles de Simulación")
        with st.form("controles_simulacion"):
            producto_seleccionado = st.selectbox("Producto", productos)
            descuento_pct = st.slider(
                "Ajuste de descuento sobre precio base",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                format="%d%%",
                help="Un valor positivo reduce el precio base; uno negativo aplica un recargo.",
            )
            escenario_seleccionado = st.radio(
                "Escenario de competencia",
                list(SCENARIOS),
            )
            simular = st.form_submit_button(
                "🚀 Simular Ventas",
                type="primary",
                width="stretch",
            )

    if not all(columna in df.columns for columna in COMPETITOR_COLUMNS):
        st.info(
            "El CSV contiene el precio de competencia agregado, no precios separados por "
            "Amazon, Decathlon y Deporvillage. Los escenarios aplican el ajuste al promedio agregado."
        )

    if simular:
        df_producto = df.loc[df["nombre"] == producto_seleccionado].copy()
        try:
            with st.spinner("Calculando las predicciones recursivas y comparando escenarios..."):
                resultados = {
                    nombre: _predecir_escenario(
                        df_producto,
                        modelo,
                        columnas_modelo,
                        columna_media,
                        descuento_pct,
                        ajuste_competencia,
                    )
                    for nombre, ajuste_competencia in SCENARIOS.items()
                }
        except (ValueError, KeyError, TypeError, FloatingPointError) as error:
            st.error(f"No se pudo completar la simulación: {error}")
            st.stop()

        st.session_state["simulacion_ventas"] = {
            "producto": producto_seleccionado,
            "descuento_pct": descuento_pct,
            "escenario_seleccionado": escenario_seleccionado,
            "resultados": resultados,
        }

    if "simulacion_ventas" not in st.session_state:
        st.title("📈 Simulación de ventas · Noviembre 2025")
        st.info("Selecciona los controles del panel y pulsa **Simular Ventas** para generar el pronóstico.")
        return

    simulacion = st.session_state["simulacion_ventas"]
    df_resultado = simulacion["resultados"][simulacion["escenario_seleccionado"]]

    st.title("📈 Simulación de ventas · Noviembre 2025")
    st.subheader(f"🛍️ {simulacion['producto']}")
    st.caption(
        f"Escenario del gráfico: **{simulacion['escenario_seleccionado']}** · "
        f"Ajuste de descuento: **{simulacion['descuento_pct']:+d}%**"
    )

    unidades_totales = float(df_resultado["unidades_predichas"].sum())
    ingresos_totales = float(df_resultado["ingresos_proyectados"].sum())
    precio_promedio = float(df_resultado["precio_venta"].mean())
    descuento_promedio = float(df_resultado["descuento_aplicado_pct"].mean())

    st.markdown("### ✨ Resumen de la proyección")
    kpi_unidades, kpi_ingresos, kpi_precio, kpi_descuento = st.columns(4)
    kpi_unidades.metric("Unidades totales proyectadas", _formatear_numero(unidades_totales))
    kpi_ingresos.metric("Ingresos proyectados", _formatear_euros(ingresos_totales))
    kpi_precio.metric("Precio promedio de venta", _formatear_euros(precio_promedio))
    kpi_descuento.metric("Descuento promedio", f"{_formatear_numero(descuento_promedio)}%")

    st.markdown("---")
    st.markdown("### 📅 Predicción diaria")
    figura, eje = plt.subplots(figsize=(13, 4.8))
    sns.lineplot(
        data=df_resultado,
        x="dia_mes",
        y="unidades_predichas",
        color="#667eea",
        linewidth=2.8,
        marker="o",
        markersize=5,
        legend=False,
        ax=eje,
    )
    unidades_black_friday = float(
        df_resultado.loc[df_resultado["dia_mes"] == 28, "unidades_predichas"].iloc[0]
    )
    max_unidades = max(float(df_resultado["unidades_predichas"].max()), 1.0)
    eje.axvline(28, color="#d92d20", linestyle="--", linewidth=1.8, alpha=0.85)
    eje.scatter(
        [28],
        [unidades_black_friday],
        color="#d92d20",
        s=100,
        edgecolor="white",
        linewidth=1.5,
        zorder=5,
    )
    eje.annotate(
        "Black Friday · 28 nov",
        xy=(28, unidades_black_friday),
        xytext=(21, max_unidades * 1.14),
        color="#b42318",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#d92d20", "lw": 1.4},
    )
    eje.set_title("Unidades predichas por día", loc="left", fontweight="bold", pad=14)
    eje.set_xlabel("Día de noviembre")
    eje.set_ylabel("Unidades predichas")
    eje.set_xticks(range(1, 31))
    eje.set_ylim(bottom=0, top=max_unidades * 1.35)
    eje.grid(axis="x", visible=False)
    figura.tight_layout()
    st.pyplot(figura, width="stretch")
    plt.close(figura)

    st.markdown("---")
    st.markdown("### 🧾 Detalle diario")
    tabla = df_resultado[
        [
            "fecha",
            "dia_semana_es",
            "precio_venta",
            "precio_competencia",
            "descuento_aplicado_pct",
            "unidades_predichas",
            "ingresos_proyectados",
        ]
    ].copy()
    tabla["fecha"] = tabla["fecha"].dt.strftime("%d/%m/%Y")
    tabla.loc[tabla.index[27], "fecha"] = f"🛍️ {tabla.loc[tabla.index[27], 'fecha']}"
    tabla = tabla.rename(
        columns={
            "fecha": "Fecha",
            "dia_semana_es": "Día de la semana",
            "precio_venta": "Precio venta",
            "precio_competencia": "Precio competencia",
            "descuento_aplicado_pct": "Descuento aplicado",
            "unidades_predichas": "Unidades predichas",
            "ingresos_proyectados": "Ingresos proyectados",
        }
    )
    formatos = {
        "Precio venta": _formatear_euros,
        "Precio competencia": _formatear_euros,
        "Descuento aplicado": lambda valor: f"{_formatear_numero(valor)}%",
        "Unidades predichas": _formatear_numero,
        "Ingresos proyectados": _formatear_euros,
    }
    st.dataframe(
        tabla.style.apply(_destacar_black_friday, axis=1).format(formatos),
        width="stretch",
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("### ⚖️ Comparativa de escenarios de competencia")
    columnas_escenarios = st.columns(3)
    for columna, nombre_escenario in zip(columnas_escenarios, SCENARIOS):
        df_escenario = simulacion["resultados"][nombre_escenario]
        total_unidades_escenario = float(df_escenario["unidades_predichas"].sum())
        total_ingresos_escenario = float(df_escenario["ingresos_proyectados"].sum())
        with columna:
            st.markdown(f"#### {nombre_escenario}")
            st.metric("Unidades proyectadas", _formatear_numero(total_unidades_escenario))
            st.metric("Ingresos proyectados", _formatear_euros(total_ingresos_escenario))
            if nombre_escenario == simulacion["escenario_seleccionado"]:
                st.caption("Escenario mostrado en el gráfico y la tabla")
    st.caption(
        f"Los tres escenarios mantienen el ajuste de descuento seleccionado "
        f"({simulacion['descuento_pct']:+d}%)."
    )


if __name__ == "__main__":
    main()

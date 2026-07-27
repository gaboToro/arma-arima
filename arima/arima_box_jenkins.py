import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import acf, pacf

# ==============================================================================
# CONFIGURACIÓN DE LA INTERFAZ GRÁFICA (STREAMLIT)
# ==============================================================================
st.set_page_config(page_title="Metodología Box-Jenkins interactiva", layout="wide")

st.title("🔄 El Procedimiento Box-Jenkins: Nuestro Mapa de Ruta")
st.write("Carga tu propio dataset en formato CSV y analiza paso a paso la serie temporal.")

# ==============================================================================
# BLOQUE DE CARGA Y PROCESAMIENTO DINÁMICO DE DATOS
# ==============================================================================
st.sidebar.header("📁 Carga de Datos")
archivo_subido = st.sidebar.file_uploader("Sube tu archivo CSV aquí", type=["csv"])

if archivo_subido is not None:
    try:
        # PREEVALUACIÓN: Lee solo 5 filas para extraer los nombres de las columnas sin saturar la memoria
        df_previo = pd.read_csv(archivo_subido, nrows=5)
        columnas = df_previo.columns.tolist()
        
        st.sidebar.subheader("⚙️ Configuración de Columnas")
        col_fecha = st.sidebar.selectbox("Selecciona la columna de FECHA:", columnas, index=0)
        col_valores = st.sidebar.selectbox("Selecciona la columna de VALORES (Variable a predecir):", columnas, index=1 if len(columnas) > 1 else 0)
        
        # DEFINICIÓN DE FRECUENCIA: Necesaria para que los modelos ARIMA entiendan los saltos de tiempo (pasos)
        frecuencia = st.sidebar.selectbox(
            "Selecciona la frecuencia de tus datos:",
            options=["MS", "ME", "D", "W", "YS"],
            format_func=lambda x: {
                "MS": "Mensual (Inicio de Mes - Ej: 1960-01-01)",
                "ME": "Mensual (Fin de Mes - Ej: 1960-01-31)",
                "D": "Diario",
                "W": "Semanal",
                "YS": "Anual"
            }[x]
        )
        
        # PROCESAMIENTO PANDAS: Volvemos al inicio del archivo cargado para indexarlo por fecha y ordenarlo cronológicamente
        archivo_subido.seek(0)
        df = pd.read_csv(archivo_subido, parse_dates=[col_fecha], index_col=col_fecha)
        df = df.asfreq(frecuencia)
        df = df.sort_index()
        
        # LIMPIEZA CRÍTICA: Se eliminan valores nulos (NaN) ya que los algoritmos de Statsmodels fallan si hay huecos
        serie = df[col_valores].dropna() 
        
        st.info(f"📋 **Dataset activo:** {archivo_subido.name} | **Registros totales:** {len(df)}")
        with st.expander("🔍 Ver las primeras filas de los datos cargados"):
            st.dataframe(df.head(10))
            
    except Exception as e:
        st.error(f"Error al procesar el archivo CSV: {e}")
        st.stop()
else:
    st.warning("👈 Por favor, sube un archivo CSV en la barra lateral izquierda para comenzar a trabajar.")
    st.stop()


# ==============================================================================
# CREACIÓN DE LAS PESTAÑAS (ETAPAS DE BOX-JENKINS)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Identificación (Estacionariedad)", 
    "2. Estimación (Selección p y q)", 
    "3. Diagnóstico (AIC / BIC)", 
    "4. Pronóstico Futuro"
])

# ------------------------------------------------------------------------------
# PASO 1: IDENTIFICACIÓN (ANÁLISIS DE ESTACIONARIEDAD)
# ------------------------------------------------------------------------------
with tab1:
    st.header("📋 PASO 1: Identificación")
    st.subheader("¿Es estacionaria?")
    
    col1_1, col1_2 = st.columns([2, 1])
    
    with col1_2:
        st.markdown("**¿Qué es la diferenciación?**")
        st.write("Restar el valor anterior ($Y_t - Y_{t-1}$) ayuda a estabilizar la media eliminando tendencias (tal como viste en tu PDF).")
        d_usuario = st.slider("Selecciona el orden de diferenciación (d):", min_value=0, max_value=2, value=0)
    
    # OPERACIÓN MATEMÁTICA: Aplicación de la diferencia temporal usando numpy/pandas (.diff())
    if d_usuario > 0:
        serie_transformada = serie.diff(d_usuario).dropna()
        titulo_grafico = f"Serie Diferenciada (d = {d_usuario})"
    else:
        serie_transformada = serie
        titulo_grafico = "Serie Original (Antes de aplicar diferenciación)"
        
    with col1_1:
        fig_serie = go.Figure()
        fig_serie.add_trace(go.Scatter(x=serie_transformada.index, y=serie_transformada.values, mode='lines', name=col_valores))
        fig_serie.update_layout(title=titulo_grafico, xaxis_title="Fecha", yaxis_title=col_valores, template="plotly_dark")
        st.plotly_chart(fig_serie, use_container_width=True)
        
    # ==========================================================================
    # 🔥 EXPLICACIÓN EN EXPOSICIÓN: PRUEBA DE ESTACIONARIEDAD (ADF TEST)
    # Aquí se ejecuta formalmente el Test de Dickey-Fuller Aumentado para validar
    # estadísticamente si la serie tiene varianza y media constantes.
    # ==========================================================================
    try:
        resultado_adf = adfuller(serie_transformada)
        p_valor = resultado_adf[1]  # El segundo elemento del array devuelto es el p-value
        
        st.metric(label="p-valor de la Prueba Dickey-Fuller", value=f"{p_valor:.4f}")
        if p_valor <= 0.05:
            st.success("✨ ¡Conclusión: La serie actual ES ESTACIONARIA! Ya puedes pasar al Paso 2.")
        else:
            st.warning("⚠️ Conclusión: La serie NO es estacionaria. Prueba subiendo el orden de diferenciación (d = 1 o 2).")
    except Exception as e:
        st.error(f"No se pudo calcular el test de estacionariedad: {e}")

# ------------------------------------------------------------------------------
# PASO 2: ESTIMACIÓN (CÁLCULO DE AUTOCORRELACIONES ACF Y PACF)
# ------------------------------------------------------------------------------
with tab2:
    st.header("📐 PASO 2: Estimación (Identificación de Parámetros)")
    st.markdown(
        """
    En esta etapa definimos los valores de **p** (AutoRegresivo) y **q** (Media Móvil) analizando los desfases (*lags*). 
    Imagina que las líneas azules horizontales en los gráficos (si existieran en software tradicional) o el comportamiento de caída de las barras determinan el fin del efecto temporal.
    """
    )

    try:
        # CONTROL DE HOLGURA: Calcula el máximo de rezagos permitidos según el tamaño de la muestra cargada
        lags = min(20, len(serie_transformada) // 2 - 1)
        
        # ==========================================================================
        # 🔥 OPERACIONES DE ACF Y PACF
        # Aquí la librería 'statsmodels' calcula matemáticamente los coeficientes de correlación:
        # - acf(): Evalúa la correlación lineal global entre periodos distantes (Define 'q').
        # - pacf(method='ywm'): Autocorrelación Parcial usando ecuaciones de Yule-Walker.
        #   Elimina el ruido de los periodos intermedios para ver la relación pura (Define 'p').
        # ==========================================================================
        acf_vals = acf(serie_transformada, nlags=lags)
        pacf_vals = pacf(serie_transformada, nlags=lags, method="ywm")
        lag_counts = np.arange(lags + 1)

        # ---- BLOQUE 1: GRÁFICO ACF & EXPLICACIÓN DE Q ----
        st.subheader("1. Determinación de 'q' mediante el gráfico ACF")
        col_acf_graf, col_acf_txt = st.columns([2, 1])

        with col_acf_graf:
            fig_acf = go.Figure(go.Bar(x=lag_counts, y=acf_vals, name="ACF"))
            fig_acf.update_layout(title="Función de Autocorrelación (ACF)", template="plotly_dark")
            st.plotly_chart(fig_acf, use_container_width=True)

        with col_acf_txt:
            st.markdown("### 🎯 ¿Cómo definir la **q**?")
            st.write("El gráfico **ACF** mide la relación entre $Y_t$ y sus pasados. Nos sirve para identificar la parte de **Media Móvil (MA)**.")
            st.info(
                """
            **Regla de Oro (MA - q):**
            * Si las barras **se cortan abruptamente** después de un lag *'k'* (y el resto son casi cero), sugiere un modelo **MA(q)** donde $q = k$.
            * Si las barras decrecen de forma **exponencial o senoidal** (suave), la serie pide un componente AR en su lugar ($q = 0$).
            """
            )

        st.markdown("---")

        # ---- BLOQUE 2: GRÁFICO PACF & EXPLICACIÓN DE P ----
        st.subheader("2. Determinación de 'p' mediante el gráfico PACF")
        col_pacf_graf, col_pacf_txt = st.columns([2, 1])

        with col_pacf_graf:
            fig_pacf = go.Figure(go.Bar(x=lag_counts, y=pacf_vals, name="PACF"))
            fig_pacf.update_layout(title="Función de Autocorrelación Parcial (PACF)", template="plotly_dark")
            st.plotly_chart(fig_pacf, use_container_width=True)

        with col_pacf_txt:
            st.markdown("### 🎯 ¿Cómo definir la **p**?")
            st.write("El gráfico **PACF** mide la correlación limpia entre desfases, eliminando los efectos intermedios. Nos sirve para identificar la parte **AutoRegresiva (AR)**.")
            st.info(
                """
            **Regla de Oro (AR - p):**
            * Si las barras **se cortan abruptamente** en el lag *'k'*, sugiere un modelo **AR(p)** donde $p = k$.
            * Si las barras mueren de forma **exponencial o amortiguada**, el proceso es probablemente un MA ($p = 0$).
            """
            )

        # ---- BLOQUE 3: RESUMEN DE COMPORTAMIENTO TEÓRICO ----
        st.markdown("---")
        st.subheader("💡 Resumen de Patrones Teóricos para la Audiencia")

        guia_datos = {
            "Modelo Teórico": ["AutoRegresivo - AR(p)", "Media Móvil - MA(q)", "Mixto - ARMA(p, q)"],
            "Gráfico ACF (Ventas Totales)": ["Muere exponencialmente / amortiguado", "Se corta abruptamente en el lag q", "Muere exponencialmente"],
            "Gráfico PACF (Ventas Parciales)": ["Se corta abruptamente en el lag p", "Muere exponencialmente / amortiguado", "Muere exponencialmente"],
        }
        st.table(pd.DataFrame(guia_datos))

    except Exception as e:
        st.error(f"Error generando análisis del Paso 2: {e}")

# ------------------------------------------------------------------------------
# PASO 3: DIAGNÓSTICO (AJUSTE Y EVALUACIÓN DE CRITERIOS AIC / BIC)
# ------------------------------------------------------------------------------
with tab3:
    st.header("🧪 PASO 3: Diagnóstico")
    st.subheader("Comparación de Modelos Candidatos")
    st.write("Evaluación automática de 3 estructuras comunes basadas en tu nivel de diferenciación ($d$).")
    
    # ARQUITECTURA DE PRUEBA: Definición de las tres tuplas de candidatos para evaluar en el bucle loop
    modelos_candidatos = [
        (1, d_usuario, 1),
        (2, d_usuario, 1),
        (1, d_usuario, 2)
    ]
    
    resultados_tabla = []
    
    # BUCLE DE AJUSTE (FIT LOOP): Itera, entrena cada modelo y extrae sus métricas de penalización
    for p_c, d_c, q_c in modelos_candidatos:
        try:
            # ==========================================================================
            # 🔥 EXPLICACIÓN EN EXPOSICIÓN: ESTIMACIÓN POR MÁXIMA VEROSIMILITUD
            # La función .fit() calcula internamente los coeficientes óptimos mediante algoritmos 
            # de optimización numérica (mecanismo subyacente de estimación).
            # ==========================================================================
            m = ARIMA(serie, order=(p_c, d_c, q_c)).fit()
            
            # EXTRACCIÓN DE LOG-LIKELIHOOD PENALIZADA:
            # - m.aic: Criterio de Akaike. Penaliza la cantidad de parámetros para evitar sobreajuste.
            # - m.bic: Criterio Bayesiano. Es más estricto con modelos complejos si la muestra es grande.
            resultados_tabla.append({
                "MODELO": f"ARIMA ({p_c}, {d_c}, {q_c})",
                "AIC": round(m.aic, 2),
                "BIC": round(m.bic, 2)
            })
        except:
            resultados_tabla.append({"MODELO": f"ARIMA ({p_c}, {d_c}, {q_c})", "AIC": "Error de ajuste", "BIC": "Error de ajuste"})
            
    res_df = pd.DataFrame(resultados_tabla)
    st.table(res_df)
    st.info("💡 REGLA DE ORO: El mejor modelo estadístico es el que tiene los valores AIC y BIC MENORES.")

# ------------------------------------------------------------------------------
# PASO 4: PRONÓSTICO (PREDICCIÓN MATEMÁTICA Y EXTRACCIÓN FUTURA)
# ------------------------------------------------------------------------------
with tab4:
    st.header("🔮 PASO 4: Pronóstico")
    st.subheader("Predicción del Futuro")
    
    col4_1, col4_2 = st.columns([1, 3])
    
    with col4_1:
        st.write("Configura los parámetros del modelo definitivo:")
        p_final = st.number_input("Parámetro p (AR):", min_value=0, max_value=3, value=1)
        d_final = st.number_input("Parámetro d (I):", min_value=0, max_value=2, value=d_usuario)
        q_final = st.number_input("Parámetro q (MA):", min_value=0, max_value=3, value=1)
        
        pasos_a_predecir = st.slider("Períodos futuros a proyectar:", min_value=1, max_value=24, value=6)

    try:
        # ==========================================================================
        # 🔥 EXPLICACIÓN EN EXPOSICIÓN: EJECUCIÓN DEL PRONÓSTICO (FORECASTING)
        # 1. .fit() -> Ajusta la combinación final seleccionada por el usuario en los controles.
        # 2. .get_forecast(steps) -> Proyecta matemáticamente 'n' pasos hacia adelante usando
        #    la ecuación en diferencias estimada del modelo ARIMA.
        # ==========================================================================
        modelo_final = ARIMA(serie, order=(p_final, d_final, q_final)).fit()
        pronostico = modelo_final.get_forecast(steps=pasos_a_predecir)
        
        # EXTRACCIÓN DE RESULTADOS:
        # - predicted_mean: El promedio esperado de la predicción (la línea roja del gráfico).
        # - conf_int(): El intervalo de confianza superior e inferior (la zona de incertidumbre sombreada).
        pred_media = pronostico.predicted_mean
        intervalo_confianza = pronostico.conf_int()
        
        with col4_2:
            fig_final = go.Figure()
            
            # 1. Gráfica de Datos Históricos (Curva de origen del CSV)
            fig_final.add_trace(go.Scatter(
                x=serie.index, 
                y=serie.values, 
                mode='lines', 
                name='Histórico'
            ))
            
            # 2. Gráfica de la Predicción
            fig_final.add_trace(go.Scatter(
                x=pred_media.index, 
                y=pred_media.values, 
                mode='lines+markers' if pasos_a_predecir == 1 else 'lines', 
                name='Pronóstico', 
                line=dict(color='red')
            ))
            
            # 3. Construcción del Polígono del Intervalo de Confianza (Sombra)
            # Transforma estructuras complejas de fechas a listas nativas para prevenir errores de tipo DatetimeIndex.
            idx_confianza = list(intervalo_confianza.index)
            fig_final.add_trace(go.Scatter(
                x=idx_confianza + idx_confianza[::-1],
                y=list(intervalo_confianza.iloc[:, 0]) + list(intervalo_confianza.iloc[:, 1])[::-1],
                fill='toself',
                fillcolor='rgba(255, 0, 0, 0.15)',
                line=dict(color='rgba(255,0,0,0)'),
                name='Intervalo de Confianza'
            ))
            
            fig_final.update_layout(
                title=f"Proyección usando ARIMA({p_final},{d_final},{q_final})", 
                template="plotly_dark",
                xaxis_title="Fecha",
                yaxis_title="Ventas"
            )
            st.plotly_chart(fig_final, use_container_width=True)
            
            st.write("📊 **Tabla de valores pronosticados:**")
            st.dataframe(pred_media.to_frame(name="Valor Estimado"))
            
    except Exception as e:
        st.error(f"No se pudo ajustar el modelo ARIMA con la combinación ({p_final},{d_final},{q_final}): {e}")
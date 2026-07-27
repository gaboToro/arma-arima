# ==========================================
# MODELO ARMA
# Predicción de ventas mensuales
# ==========================================

# Importamos las librerías
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import os

# Leer el archivo Excel
datos = pd.read_excel("cof.xlsx")
# Formatear la columna Mes para eliminar la hora
datos["Mes"] = pd.to_datetime(datos["Mes"]).dt.strftime("%b-%Y")

# Mostrar la tabla
print("\n================ HISTORIAL DE VENTAS ================\n")

print(tabulate(datos,
               headers="keys",
               tablefmt="fancy_grid",
               showindex=False))

# ==========================================
# CREAR CARPETA PARA GUARDAR LAS GRÁFICAS
# ==========================================

if not os.path.exists("graficas"):
    os.makedirs("graficas")

# ==========================================
# GRÁFICA DE LA SERIE TEMPORAL
# ==========================================

plt.figure(figsize=(13,6))

plt.plot(
    datos["Mes"],
    datos["Ventas"],
    marker="o",
    linewidth=2,
    markersize=6,
    label="Ventas"
)

plt.title("Serie Temporal de Ventas Mensuales", fontsize=18, fontweight="bold")

plt.xlabel("Mes", fontsize=13)

plt.ylabel("Ventas ($)", fontsize=13)

plt.xticks(rotation=45, ha="right")

plt.grid(True, linestyle="--", alpha=0.5)

plt.legend()

plt.tight_layout()

plt.savefig("graficas/serie_temporal.png", dpi=300)

plt.show()

# ==========================================
# PRUEBA DE DICKEY-FULLER AUMENTADA (ADF)
# ==========================================

print("\n==========================================")
print("PRUEBA DE ESTACIONARIEDAD (ADF)")
print("==========================================")

resultado = adfuller(datos["Ventas"])

print(f"Estadístico ADF : {resultado[0]:.4f}")
print(f"Valor p         : {resultado[1]:.4f}")
print(f"Número de rezagos utilizados : {resultado[2]}")
print(f"Número de observaciones      : {resultado[3]}")

print("\nValores críticos:")

for clave, valor in resultado[4].items():
    print(f"{clave}: {valor:.4f}")

# Interpretación

if resultado[1] < 0.05:
    print("\n✅ CONCLUSIÓN:")
    print("La serie ES estacionaria.")
    print("Se puede aplicar un modelo ARMA.")
else:
    print("\n❌ CONCLUSIÓN:")
    print("La serie NO es estacionaria.")
    print("No es recomendable aplicar ARMA directamente.")

    # ==========================================
# GRÁFICA ACF
# ==========================================

print("\nGenerando gráfica ACF...")

fig, ax = plt.subplots(figsize=(10,5))

plot_acf(
    datos["Ventas"],
    lags=12,
    ax=ax
)

plt.title("Función de Autocorrelación (ACF)", fontsize=16)

plt.tight_layout()

plt.savefig("graficas/acf.png", dpi=300)

plt.show()

# ==========================================
# GRÁFICA PACF
# ==========================================

print("\nGenerando gráfica PACF...")

fig, ax = plt.subplots(figsize=(10,5))

plot_pacf(
    datos["Ventas"],
    lags=12,
    method="ywm",
    ax=ax
)

plt.title("Función de Autocorrelación Parcial (PACF)", fontsize=16)

plt.tight_layout()

plt.savefig("graficas/pacf.png", dpi=300)

plt.show()

# ==========================================
# COMPARACIÓN DE MODELOS ARMA
# ==========================================

from statsmodels.tsa.arima.model import ARIMA

print("\n====================================")
print("COMPARACIÓN DE MODELOS ARMA")
print("====================================")

modelos = [
    (1,1),
    (2,1),
    (1,2),
    (2,2)
]

resultados = []

mejor_aic = float("inf")
mejor_modelo = None
mejor_resultado = None

for p, q in modelos:

    try:

        modelo = ARIMA(datos["Ventas"], order=(p,0,q))

        ajuste = modelo.fit()

        resultados.append({
            "Modelo": f"ARMA({p},{q})",
            "AIC": round(ajuste.aic,2),
            "BIC": round(ajuste.bic,2)
        })

        if ajuste.aic < mejor_aic:
            mejor_aic = ajuste.aic
            mejor_modelo = (p,q)
            mejor_resultado = ajuste

    except:

        pass

tabla = pd.DataFrame(resultados)

print(tabulate(
    tabla,
    headers="keys",
    tablefmt="fancy_grid",
    showindex=False
))

print("\n====================================")
print("MEJOR MODELO")
print("====================================")

print(f"ARMA{mejor_modelo}")

print(f"AIC : {mejor_resultado.aic:.2f}")
print(f"BIC : {mejor_resultado.bic:.2f}")

# ==========================================
# RESUMEN DEL MEJOR MODELO
# ==========================================

print("\n====================================")
print("RESUMEN DEL MODELO")
print("====================================")

print(mejor_resultado.summary())
# ==========================================
# PREDICCIÓN
# ==========================================

pred = mejor_resultado.forecast(steps=6)

prediccion = pd.DataFrame({

    "Mes":[
        "Ene-2026",
        "Feb-2026",
        "Mar-2026",
        "Abr-2026",
        "May-2026",
        "Jun-2026"
    ],

    "Ventas Pronosticadas":pred.round(2)

})

print("\n====================================")
print("PREDICCIÓN")
print("====================================")

print(tabulate(
    prediccion,
    headers="keys",
    tablefmt="fancy_grid",
    showindex=False
))

# ==========================================
# GRÁFICA DE PREDICCIÓN
# ==========================================

plt.figure(figsize=(12,6))

# Datos históricos
plt.plot(
    datos["Ventas"],
    marker="o",
    linewidth=2,
    label="Histórico"
)

# Predicción
plt.plot(
    range(len(datos), len(datos)+6),
    pred,
    marker="o",
    linewidth=3,
    label="Predicción"
)

plt.title("Predicción de Ventas con el Modelo ARMA")

plt.xlabel("Mes")

plt.ylabel("Ventas")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig("graficas/prediccion.png", dpi=300)

plt.show()

# ==========================================
# PARÁMETROS DEL MODELO
# ==========================================

parametros = pd.DataFrame({

    "Parámetro":[
        "Constante",
        "AR(1)",
        "MA(1)",
        "Sigma²",
        "AIC",
        "BIC"
    ],

    "Valor":[

        round(mejor_resultado.params["const"],4),

        round(mejor_resultado.params["ar.L1"],4),

        round(mejor_resultado.params["ma.L1"],4),

        round(mejor_resultado.params["sigma2"],4),

        round(mejor_resultado.aic,2),

        round(mejor_resultado.bic,2)

    ]

})

print("\n====================================")
print("PARÁMETROS DEL MODELO")
print("====================================")

print(tabulate(
    parametros,
    headers="keys",
    tablefmt="fancy_grid",
    showindex=False
))
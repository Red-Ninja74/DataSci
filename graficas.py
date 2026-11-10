import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

UMBRAL = 0.37  # el mismo de modelo_rf.py
AZUL = "#2a78d6"
GRIS = "#a3a29c"

plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figuras", exist_ok=True)

# Probabilidades del modelo guardado en el periodo de prueba (2015-2025)
df = pd.read_csv("dataset_mx_1981-2025.csv", parse_dates=["fecha"])
modelo = joblib.load("modelo_ciclon_72h_rf.pkl")
test = df[df.fecha.dt.year >= 2015].dropna(subset=["ciclon_72h"]).copy()
test["prob"] = modelo.predict_proba(test[modelo.feature_names_in_])[:, 1]

real = test.ciclon_72h == 1
detectados_50 = ((test.prob >= 0.5) & real).sum()
detectados_37 = ((test.prob >= UMBRAL) & real).sum()
perdidos_50 = real.sum() - detectados_50
perdidos_37 = real.sum() - detectados_37
falsas_50 = ((test.prob >= 0.5) & ~real).sum()
falsas_37 = ((test.prob >= UMBRAL) & ~real).sum()

# Slide 6: casos positivos antes y después
antes = 54  # huracan_72h del dataset anterior (solo Cancún, 200 km), que ya no existe
despues = df.ciclon_72h.sum()
fig, ax = plt.subplots(figsize=(9, 5.5))
barras = ax.bar(["1 city, 200 km,\nhurricanes only", "6 cities, 300 km,\nstorms + hurricanes"],
                [antes, despues], color=[GRIS, AZUL], width=0.55)
ax.bar_label(barras, fmt="{:,.0f}", padding=6)
ax.set_ylim(0, despues * 1.15)
ax.set_yticks([])
ax.set_title("Positive examples for training (cyclone in next 72 h)", fontweight="bold")
fig.savefig("figuras/slide06_positivos.png", dpi=200, bbox_inches="tight")

# Slide 7: un árbol del bosque (el modelo tiene 100), solo los primeros 2 niveles
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(modelo.estimators_[0], max_depth=2, feature_names=modelo.feature_names_in_,
          class_names=["No cyclone", "Cyclone"], filled=True, rounded=True,
          impurity=False, proportion=True, fontsize=12, ax=ax)
ax.set_title("One of the 100 trees in our Random Forest (first 2 levels)", fontsize=18, fontweight="bold")
fig.savefig("figuras/slide07_arbol.png", dpi=200, bbox_inches="tight")

# Slide 7: variables más importantes, promedio de los 100 árboles
importancia = pd.Series(modelo.feature_importances_, modelo.feature_names_in_).nlargest(10).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
barras = ax.barh(importancia.index, importancia.values * 100, color=AZUL, height=0.6)
ax.bar_label(barras, fmt="{:.1f} %", padding=6)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_title("Top 10 variables the model relies on", fontweight="bold")
fig.savefig("figuras/slide07_importancia.png", dpi=200, bbox_inches="tight")

# Slide 8: división por tiempo
fig, ax = plt.subplots(figsize=(12, 2.5))
ax.barh(0, 2015 - 1981, left=1981, color=GRIS, height=0.5)
ax.barh(0, 2026 - 2015, left=2015, color=AZUL, height=0.5)
ax.text(1998, 0, "TRAIN  1981-2014", ha="center", va="center", color="white", fontweight="bold")
ax.text(2020.5, 0, "TEST  2015-2025", ha="center", va="center", color="white", fontweight="bold")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title("Split by time: the model is tested on years it never saw", fontweight="bold")
fig.savefig("figuras/slide08_division.png", dpi=200, bbox_inches="tight")

# Slide 8: accuracy engaña; un modelo que siempre dice "no" tiene más accuracy y 0 % de recall
etiquetas = ['Always says\n"no cyclone"', f"Our model\n({UMBRAL})"]
accuracy_siempre_no = 100 * (1 - real.mean())
accuracy_modelo = 100 * ((test.prob >= UMBRAL) == real).mean()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
barras = ax1.bar(etiquetas, [accuracy_siempre_no, accuracy_modelo], color=[GRIS, AZUL], width=0.55)
ax1.bar_label(barras, fmt="{:.1f} %", padding=6)
ax1.set_ylim(0, 115)
ax1.set_yticks([])
ax1.set_title("Accuracy", fontweight="bold")
barras = ax2.bar(etiquetas, [0, 100 * detectados_37 / real.sum()], color=[GRIS, AZUL], width=0.55)
ax2.bar_label(barras, fmt="{:.0f} %", padding=6)
ax2.set_ylim(0, 115)
ax2.set_yticks([])
ax2.set_title("Recall (cyclones caught)", fontweight="bold")
fig.suptitle("Accuracy prefers a useless model. Recall does not.", fontsize=18)
fig.tight_layout()
fig.savefig("figuras/slide08_accuracy.png", dpi=200, bbox_inches="tight")

# Slide 9: evolución del % de ciclones detectados (v2 = 24 % del modelo anterior, solo Cancún)
recall_50 = 100 * detectados_50 / real.sum()
recall_37 = 100 * detectados_37 / real.sum()
fig, ax = plt.subplots(figsize=(10, 5.5))
barras = ax.bar(["v2: Cancun only\n(0.5)", "v3: 6 cities + regional\n(0.5)", f"v4: same model\n({UMBRAL}) FINAL"],
                [24, recall_50, recall_37], color=[GRIS, GRIS, AZUL], width=0.55)
ax.bar_label(barras, fmt="{:.0f} %", padding=6)
ax.set_ylim(0, recall_37 * 1.15)
ax.set_yticks([])
ax.set_title("Cyclone days caught (recall), test 2015-2025", fontweight="bold")
fig.savefig("figuras/slide09_evolucion.png", dpi=200, bbox_inches="tight")

# Slide 10: el trade-off del umbral, en dos paneles porque las escalas son distintas
etiquetas = ["Threshold 0.5\n(default)", f"Threshold {UMBRAL}\n(ours)"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
barras = ax1.bar(etiquetas, [perdidos_50, perdidos_37], color=[GRIS, AZUL], width=0.55)
ax1.bar_label(barras, fmt="{:,.0f}", padding=6)
ax1.set_ylim(0, perdidos_50 * 1.15)
ax1.set_yticks([])
ax1.set_title("Missed cyclone days  ↓", fontweight="bold")
barras = ax2.bar(etiquetas, [falsas_50, falsas_37], color=[GRIS, AZUL], width=0.55)
ax2.bar_label(barras, fmt="{:,.0f}", padding=6)
ax2.set_ylim(0, falsas_37 * 1.15)
ax2.set_yticks([])
ax2.set_title("False alarm days  ↑", fontweight="bold")
fig.suptitle("We accept more false alarms to miss half as many cyclones", fontsize=18)
fig.tight_layout()
fig.savefig("figuras/slide10_umbral.png", dpi=200, bbox_inches="tight")

# Slide 11: huracán Milton en Cancún, con el semáforo de fondo
milton = test[(test.ciudad == "Cancun") & test.fecha.between("2024-10-01", "2024-10-12")]
con_ciclon = milton[milton.ciclon_72h == 1]
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.axhspan(0, UMBRAL, color="#0ca30c", alpha=0.12)
ax.axhspan(UMBRAL, 0.6, color="#fab219", alpha=0.12)
ax.axhspan(0.6, 1, color="#d03b3b", alpha=0.12)
ax.axhline(UMBRAL, color="gray", linestyle="--")
ax.plot(milton.fecha, milton.prob, color=AZUL, linewidth=2.5)
ax.scatter(milton.fecha, milton.prob, s=70, facecolor="white", edgecolor=AZUL, linewidth=2, zorder=3,
           label="No cyclone in next 72 h")
ax.scatter(con_ciclon.fecha, con_ciclon.prob, s=90, color=AZUL, zorder=4, label="Cyclone in next 72 h (real)")
ax.set_ylim(0, 1)
ax.set_ylabel("Probability of cyclone")
ax.legend(loc="upper left", frameon=False)
ax.set_title("Hurricane Milton, Cancun, October 2024  (green / yellow / red alert)", fontweight="bold")
fig.savefig("figuras/slide11_milton.png", dpi=200, bbox_inches="tight")

print("Gráficas guardadas en la carpeta figuras/")

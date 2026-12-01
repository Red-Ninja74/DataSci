import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay    
import matplotlib.pyplot as plt
import joblib


df = pd.read_csv("dataset_mx_1981-2025.csv")
df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce')


columnas_x = df.columns.drop(['fecha', 'ciudad', 'huracan', 'huracan_72h', 'ciclon', 'ciclon_72h'])

df = df.dropna(subset=list(columnas_x) + ['ciclon_72h'])

train = df[df.fecha.dt.year < 2015]
test = df[df.fecha.dt.year >= 2015]

X_train = train[columnas_x]
y_train = train['ciclon_72h']

X_test = test[columnas_x]
y_test = test['ciclon_72h']

modelo = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced',random_state=43)
modelo.fit(X_train, y_train)

prob = modelo.predict_proba(X_test)[:, 1] 
y_pred = (prob >= 0.37).astype(int)

precision = accuracy_score(y_test, y_pred)
print(f"Accuracy general: {precision * 100:.2f}%\n")
print("Reporte de clasificación:\n", classification_report(y_test, y_pred))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot()
plt.show()

importancia = pd.Series(modelo.feature_importances_, index=columnas_x).sort_values(ascending=False)

print("\nImportancia de las variables (top 15):")
print((importancia.head(15) * 100).round(2).astype(str) + " %")

importancia.head(15).sort_values().plot(kind="barh", figsize=(8, 6))
plt.title("Top 15 variables más importantes")
plt.xlabel("Importancia")
plt.tight_layout()
plt.show()

"""
milton = test[['fecha', 'ciudad', 'ciclon_72h']].copy()
milton['probabilidad'] = prob.round(2)
milton['alerta'] = y_pred
milton = milton[(milton.ciudad == 'Cancun') & milton.fecha.between('2024-10-01', '2024-10-12')]
print("\nHuracán Milton en Cancún:\n", milton.to_string(index=False))
"""

#joblib.dump(modelo, 'modelo_ciclon_72h_rf.pkl')

# print("\n¡Modelo y lista de columnas guardados exitosamente!")
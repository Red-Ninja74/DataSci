import keras
from keras import layers     
from keras.callbacks import EarlyStopping
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score, precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import joblib
import matplotlib.pyplot as plt

keras.utils.set_random_seed(43)

df = pd.read_csv("dataset_mx_1981-2025.csv")
df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce')

columnas_x = df.columns.drop(['fecha', 'ciudad', 'huracan', 'huracan_72h', 'ciclon', 'ciclon_72h'])

df = df.dropna(subset=list(columnas_x) + ['ciclon_72h'])

train = df[df.fecha.dt.year < 2015]
test = df[df.fecha.dt.year >= 2015]

val = train[train.fecha.dt.year >= 2010]
train = train[train.fecha.dt.year < 2010]

X_train = train[columnas_x]
y_train = train['ciclon_72h']
X_val = val[columnas_x]
y_val = val['ciclon_72h']
X_test = test[columnas_x]
y_test = test['ciclon_72h']

escala = StandardScaler().fit(X_train)
X_train = escala.transform(X_train)
X_val = escala.transform(X_val)
X_test = escala.transform(X_test)


early_stopping = EarlyStopping(
    monitor="val_loss", 
    patience=5,  
    restore_best_weights=True,  
    verbose=1,
)
'''
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(len(columnas_x),)),  
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')                     
])
'''
model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(len(columnas_x),)),  
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')                     
])


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


model.fit(X_train, y_train, epochs=100, class_weight={0: 1, 1: 50}, batch_size=32, validation_data=(X_val, y_val), #callbacks=[early_stopping]
          )
prob = model.predict(X_test).ravel()
y_pred = (prob >= 0.42).astype(int)
precision = accuracy_score(y_test, y_pred)
print(f"Accuracy general: {precision * 100:.2f}%\n")
print("Reporte de clasificación:\n", classification_report(y_test, y_pred))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
prob_val = model.predict(X_val).ravel()

# cm = confusion_matrix(y_test, y_pred)
#ConfusionMatrixDisplay(cm).plot()
#plt.show()

"""
model.save('modelo_ciclon_72h_nn.keras')
joblib.dump(escala, 'escala_nn.pkl')
for u in [0.1, 0.15, 0.2, 0.3, 0.37, 0.5]:
    pred_val = (prob_val >= u).astype(int)
    print(u, "recall:", round(recall_score(y_val, pred_val), 2), "precision:", round(precision_score(y_val, pred_val), 2))
"""
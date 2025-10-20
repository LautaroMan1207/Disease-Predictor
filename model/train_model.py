# model/train_model.py
import os
import pandas as pd
import joblib
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("model", exist_ok=True)

# Descargar dataset desde Kaggle
path = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")
print("Dataset downloaded to:", path)

# Buscar el archivo CSV dentro de la carpeta descargada
csv_path = None
for file in os.listdir(path):
    if file.endswith(".csv"):
        csv_path = os.path.join(path, file)
        break

if csv_path is None:
    raise FileNotFoundError("No CSV file found in the downloaded dataset folder.")

# Cargar dataset
df = pd.read_csv(csv_path)
print("Dataset loaded:", df.shape)

# Revisar columnas
print("Columns:", df.columns.tolist())

# Ajustar nombres de columnas si es necesario
# (Por ejemplo, si el dataset tiene "HeartDisease" en lugar de "target")
target_column = "target" if "target" in df.columns else "HeartDisease"
X = df.drop(target_column, axis=1)
y = df[target_column]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalar
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluación
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# Guardar modelo y scaler
joblib.dump(model, "model/heart_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("Model and scaler saved successfully.")

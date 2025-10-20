# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "heart_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")

# Cargar modelos
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Lista de features en el mismo orden que el dataset
FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal"
]

@app.route("/")
def home():
    return render_template("index.html", features=FEATURE_NAMES)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Recoger valores según FEATURE_NAMES para mantener orden
        values = []
        for fn in FEATURE_NAMES:
            val = request.form.get(fn)
            if val is None or val.strip() == "":
                return render_template("result.html", error=f"Missing value for {fn}")
            # oldpeak puede ser float, otros int (pero aceptamos float safe)
            try:
                values.append(float(val))
            except ValueError:
                return render_template("result.html", error=f"Invalid numeric value for {fn}")
        arr = np.array(values).reshape(1, -1)
        arr_scaled = scaler.transform(arr)
        pred = model.predict(arr_scaled)[0]
        prob = model.predict_proba(arr_scaled)[0][1]  # probabilidad de clase 1

        result_text = "Negative (No risk detected)" if pred == 1 else "Positive (Risk of heart disease)"
        return render_template("result.html", result=result_text, probability=f"{prob:.2f}")
    except Exception as e:
        return render_template("result.html", error=str(e))

if __name__ == "__main__":
    # Debug True solo localmente
    app.run(debug=True, host="0.0.0.0", port=5000)
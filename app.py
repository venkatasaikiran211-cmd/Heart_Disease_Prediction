"""
Flask Web App — Heart Disease Prediction
Loads saved model + scaler, accepts form input, returns prediction.
"""

import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

application = Flask(__name__)


# Load artifacts once at startup
model    = pickle.load(open("models/model.pkl", "rb"))
scaler   = pickle.load(open("models/scaler.pkl", "rb"))
features = pickle.load(open("models/feature_names.pkl", "rb"))


@application.route("/")
def home():
    return render_template("index.html", features=features, prediction=None)


@application.route("/predict", methods=["POST"])
def predict():
    """Read form values, scale, predict, return result."""
    try:
        values = [float(request.form.get(f, 0)) for f in features]
        arr = np.array(values).reshape(1, -1)
        arr_scaled = scaler.transform(arr)
        raw = model.predict(arr_scaled)[0]
        pred = int(raw >= 0.5)
        result = "❤️ Heart Disease Detected" if pred == 1 else "✅ No Heart Disease"
    except Exception as e:
        result = f"Error: {e}"

    return render_template("index.html", features=features, prediction=result)


if __name__ == "__main__":
    application.run(debug=True)

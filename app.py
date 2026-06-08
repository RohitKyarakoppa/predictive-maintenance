from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict")
def predict_page():
    return render_template("predict.html")

@app.route("/analytics")
def analytics():
    return render_template("analytics.html")

@app.route("/predict_result", methods=["POST"])
def predict_result():
    data = [
        float(request.form["type"]),
        float(request.form["air_temp"]),
        float(request.form["process_temp"]),
        float(request.form["speed"]),
        float(request.form["torque"]),
        float(request.form["tool_wear"])
    ]

    cols = ["Type","Air_temperature_K","Process_temperature_K",
            "Rotational_speed_rpm","Torque_Nm","Tool_wear_min"]

    df = pd.DataFrame([data], columns=cols)

    pred = model.predict(df)[0]

    result = "⚠ Machine FAILURE Risk" if pred == 1 else "✅ Machine is SAFE"

    return render_template("predict.html", prediction=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
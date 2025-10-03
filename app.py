from flask import Flask, render_template, request

import pickle

import numpy as np
 
app = Flask(__name__)
 
# Load model and scaler

model = pickle.load(open("model/churn_model.pkl", "rb"))

scaler = pickle.load(open("model/scaler.pkl", "rb"))
 
@app.route("/")

def home():

    return render_template("index.html")
 
@app.route("/predict", methods=["POST"])

def predict():

    if request.method == "POST":

        age = int(request.form["age"])

        plan = int(request.form["plan"])

        usage = int(request.form["usage"])

        monthly_charges = float(request.form["monthly_charges"])
 
        # Prepare features

        features = np.array([[age, plan, usage, monthly_charges]])

        features_scaled = scaler.transform(features)
 
        # Predict churn probability

        probability = model.predict_proba(features_scaled)[0][1] * 100

        prediction = "Churn" if probability > 50 else "No Churn"
 
        return render_template("result.html", prediction=prediction, probability=round(probability, 2))
 
if __name__ == "__main__":

    app.run(debug=True)

 
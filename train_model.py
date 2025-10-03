import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

import pickle

import matplotlib.pyplot as plt

import seaborn as sns
 
# Load dataset

data = pd.read_csv("dataset/customers.csv")
 
# EDA summary

print(data.describe())

print("\nCorrelation Matrix:\n", data.corr())
 
# Visualization examples

plt.figure(figsize=(6,4))

sns.countplot(x="plan", hue="churn", data=data)

plt.title("Churn by Plan")

plt.savefig("static/churn_by_plan.png")
 
plt.figure(figsize=(6,4))

sns.histplot(data=data, x="age", hue="churn", multiple="stack")

plt.title("Age Distribution vs Churn")

plt.savefig("static/age_vs_churn.png")
 
# Features & target

X = data[["age", "plan", "usage", "monthly_charges"]]

y = data["churn"]
 
# Train-test split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
# Scale features

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
 
# Model

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train_scaled, y_train)
 
# Save model + scaler

pickle.dump(model, open("model/churn_model.pkl", "wb"))

pickle.dump(scaler, open("model/scaler.pkl", "wb"))
 
print("✅ Model trained & saved successfully!")

 
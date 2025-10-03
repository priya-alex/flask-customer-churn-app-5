import pandas as pd
 
# Sample dataset

data = {

    "age": [25, 30, 40, 35, 50, 45, 28, 60, 55, 38],

    "plan": [1, 2, 1, 3, 2, 1, 3, 2, 3, 1],

    "usage": [300, 500, 100, 600, 200, 150, 700, 120, 650, 400],

    "monthly_charges": [50, 70, 30, 90, 40, 35, 100, 45, 95, 55],

    "churn": [0, 0, 1, 0, 1, 1, 0, 1, 0, 1]

}
 
df = pd.DataFrame(data)

df.to_csv("dataset/customers.csv", index=False)

print("✅ customers.csv generated successfully!")

 
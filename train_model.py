import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("data.csv")

# Features and target
X = data[['Hours', 'Attendance']]
y = data['Marks']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save trained model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved as model.pkl")

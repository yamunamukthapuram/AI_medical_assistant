import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("symptoms_dataset.csv")

# Features
X = data.drop("disease", axis=1)

# Target
y = data["disease"]

# Create model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# Train model
model.fit(X, y)

# Save model
pickle.dump(model, open("disease_model.pkl", "wb"))

print("✅ Medical AI Model Trained Successfully")
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

# 1. Load the data
print("Loading data...")
try:
    data = pd.read_csv("hand_data.csv")
except FileNotFoundError:
    print("Error: hand_data.csv not found. Run 'collect_data.py' first!")
    exit()

# Separate labels (letters) from coordinates (numbers)
X = data.drop('label', axis=1) # The coordinates
y = data['label']              # The letters (A, B, C...)

# 2. Train the model
print("Training AI brain... (this might take a moment)")
# RandomForest is a powerful classification algorithm
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# 3. Save the model
with open('model.p', 'wb') as f:
    pickle.dump(model, f)

print("Success! Model saved as 'model.p'. You can now run the detector.")
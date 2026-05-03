"""
Retrain and save the Iris models with current scikit-learn version
Run this script once to regenerate pickle files compatible with new sklearn versions
"""

import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('Data/iris.csv')

# Prepare features and target
X = df.drop('species', axis=1)
y = df['species']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)

# Train RandomForestClassifier
model = RandomForestClassifier(random_state=1)
model.fit(X_train, y_train)

# Save the model
pickle.dump(model, open('modeliris7.pkl', 'wb'))
pickle.dump(model, open('modeliris6.pkl', 'wb'))

print("✅ Models retrained and saved successfully!")
print(f"Training accuracy: {model.score(X_train, y_train):.4f}")
print(f"Test accuracy: {model.score(X_test, y_test):.4f}")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# -----------------------------
# LOAD TRAIN DATA
# -----------------------------
train_df = pd.read_csv("train.csv")
print("Train data loaded")
print(train_df.head())

train_df = train_df.dropna()

# Encode categorical columns
le = LabelEncoder()

for col in train_df.columns:
    if train_df[col].dtype == 'object':
        train_df[col] = le.fit_transform(train_df[col])

# Features and target
X = train_df.drop("adview", axis=1)
y = train_df["adview"]

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# PCA
pca = PCA(n_components=5)
X_train = pca.fit_transform(X_train)
X_val = pca.transform(X_val)

# ANN Model
model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500)
model.fit(X_train, y_train)

# Prediction on validation data
y_pred = model.predict(X_val)

mse = mean_squared_error(y_val, y_pred)

print("\nValidation MSE:", mse)
print("Sample predictions:", y_pred[:5])

# -----------------------------
# LOAD TEST DATA
# -----------------------------
test_df = pd.read_csv("test.csv")
print("\nTest data loaded")
print(test_df.head())

vidid = test_df["vidid"]

test_df = test_df.dropna()

for col in test_df.columns:
    if test_df[col].dtype == 'object':
        test_df[col] = le.fit_transform(test_df[col])

X_test = scaler.transform(test_df)
X_test = pca.transform(X_test)

test_predictions = model.predict(X_test)

print("\nTest Predictions:")
print(test_predictions[:5])

# Save output
output = pd.DataFrame({
    "vidid": vidid[:len(test_predictions)],
    "adview": test_predictions
})

output.to_csv("result.csv", index=False)

print("\nresult.csv created successfully")
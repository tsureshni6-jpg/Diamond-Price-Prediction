import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")
df = pd.read_csv("diamonds.csv")

print(df.head())
print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())
df.drop_duplicates()
df = df.drop_duplicates()

print("\nDataset after removing duplicates:")
print(df.shape)
X = df.drop("price", axis=1)
y = df["price"]

print("\nInput Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

categorical_features = ["cut", "color", "clarity"]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ],
    remainder="passthrough"
)

print("\nCategorical columns encoded successfully!")
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nRandom Forest model created successfully!")

from sklearn.pipeline import Pipeline

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

print("\nPipeline created successfully!")

print("\nTraining the model...")

pipeline.fit(X_train, y_train)

print("Model trained successfully!")

print("\nMaking predictions...")

y_pred = pipeline.predict(X_test)

print("Predictions completed successfully!")
print("\nFirst 10 Predicted Prices:")
print(y_pred[:10])

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Diamond Prices")

plt.show()

new_diamond = pd.DataFrame({
    "carat": [1.0],
    "cut": ["Fair"],
    "color": ["G"],
    "clarity": ["VS1"],
    "depth": [61.5],
    "table": [58.0],
    "x": [6.4],
    "y": [6.3],
    "z": [3.9]
})

predicted_price = pipeline.predict(new_diamond)

print("\nNew Diamond Details:")
print(new_diamond)

print("\nPredicted Diamond Price: ₹", round(predicted_price[0], 2))
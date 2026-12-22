
# ============================================================
# OASIS INFOBYTE - DATA SCIENCE INTERNSHIP
# TASK 2: CAR PRICE PREDICTION USING MACHINE LEARNING
# ============================================================

# STEP 1: IMPORT LIBRARIES

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# STEP 2: CREATE SCREENSHOTS FOLDER

os.makedirs("screenshots", exist_ok=True)

print("Screenshots folder is ready!")

# STEP 3: LOAD DATASET

# Keep your CSV file in the same folder as this Python file.
possible_files = [
    "CAR DETAILS FROM CAR DEKHO.csv",
    "Car details v3.csv",
    "car data.csv"
]

file_path = None

for file in possible_files:
    if os.path.exists(file):
        file_path = file
        break

if file_path is None:
    raise FileNotFoundError(
        "Dataset CSV not found. Place your CarDekho CSV "
        "in the same folder as this Python file."
    )

df = pd.read_csv(file_path)

print("\nDataset loaded:", file_path)

# STEP 4: STANDARDISE COLUMN NAMES

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Support common CarDekho column variations
df = df.rename(columns={
    "car_name": "name",
    "selling_type": "seller_type",
    "selling_price": "selling_price",
    "driven_kms": "km_driven"
})

required_columns = [
    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Required columns are missing: "
        + str(missing_columns)
        + "\nAvailable columns: "
        + str(df.columns.tolist())
    )

# Keep required columns only
df = df[required_columns].copy()

# STEP 5: EXPLORE DATASET

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# STEP 6: DATA CLEANING

# Remove duplicate records
df = df.drop_duplicates().copy()

# Convert numeric columns
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["selling_price"] = pd.to_numeric(
    df["selling_price"], errors="coerce"
)
df["km_driven"] = pd.to_numeric(
    df["km_driven"], errors="coerce"
)

# Remove rows without a valid target price
df = df.dropna(subset=["selling_price"])

# Remove invalid prices and invalid years
df = df[
    (df["selling_price"] > 0) &
    (df["year"].between(1900, 2026))
].copy()

# STEP 7: FEATURE ENGINEERING

# Calculate car age
df["car_age"] = 2026 - df["year"]

# Extract brand from car name
df["brand"] = (
    df["name"]
    .astype("string")
    .str.strip()
    .str.split()
    .str[0]
)

# Remove original name and year columns
df = df.drop(columns=["name", "year"])

# Display cleaned data
print("\n========== CLEANED DATA ==========")
print(df.head())

print("\nRemaining missing values:")
print(df.isnull().sum())

# STEP 8: EXPLORATORY DATA ANALYSIS

# Selling price distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    df["selling_price"],
    kde=True
)

plt.title("Distribution of Car Selling Prices")
plt.xlabel("Selling Price")
plt.ylabel("Number of Cars")

plt.tight_layout()

plt.savefig(
    "screenshots/price_distribution.png",
    bbox_inches="tight"
)

plt.close("all")

# Selling price by fuel type
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="fuel",
    y="selling_price"
)

plt.title("Car Selling Price by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Selling Price")

plt.tight_layout()

plt.savefig(
    "screenshots/price_by_fuel.png",
    bbox_inches="tight"
)

plt.close("all")

# Car age vs selling price
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="car_age",
    y="selling_price",
    alpha=0.6
)

plt.title("Car Age vs Selling Price")
plt.xlabel("Car Age (Years)")
plt.ylabel("Selling Price")

plt.tight_layout()

plt.savefig(
    "screenshots/car_age_vs_price.png",
    bbox_inches="tight"
)

plt.close("all")

# Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "screenshots/correlation_heatmap.png",
    bbox_inches="tight"
)

plt.close("all")

print("\nEDA graphs saved successfully!")

# STEP 9: SELECT FEATURES AND TARGET

X = df.drop(columns=["selling_price"])

y = df["selling_price"]

numeric_features = [
    "km_driven",
    "car_age"
]

categorical_features = [
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "brand"
]

# STEP 10: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 11: PREPROCESSING

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)

# STEP 12: CREATE MACHINE LEARNING MODELS

models = {

    "Linear Regression": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression())
        ]
    ),

    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

}

# STEP 13: TRAIN AND EVALUATE MODELS

results = {}

for model_name, model in models.items():

    print("\n====================================")
    print("MODEL:", model_name)
    print("====================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results[model_name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# STEP 14: COMPARE MODELS

print("\n========== MODEL COMPARISON ==========")

for model_name, metrics in results.items():

    print("\n", model_name)

    print("MAE:", round(metrics["MAE"], 2))

    print("RMSE:", round(metrics["RMSE"], 2))

    print("R2 Score:", round(metrics["R2"], 4))

# Select model with highest R2 score
best_model_name = max(
    results,
    key=lambda name: results[name]["R2"]
)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# STEP 15: FEATURE IMPORTANCE
# STEP 15: RANDOM FOREST FEATURE IMPORTANCE

rf_model = models["Random Forest"]

fitted_preprocessor = rf_model.named_steps["preprocessor"]
fitted_rf = rf_model.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()

importances = fitted_rf.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Important Features - Random Forest")
plt.tight_layout()

plt.savefig(
    "screenshots/feature_importance.png",
    bbox_inches="tight"
)

plt.close("all")

print("\nFeature importance graph saved!")
# STEP 16: RESIDUAL PLOT FOR BEST MODEL

best_predictions = best_model.predict(X_test)

residuals = y_test - best_predictions

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=best_predictions,
    y=residuals,
    alpha=0.6
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residual Plot - Best Model")
plt.xlabel("Predicted Selling Price")
plt.ylabel("Actual - Predicted Price")

plt.tight_layout()

plt.savefig(
    "screenshots/residual_plot.png",
    bbox_inches="tight"
)

plt.close("all")

# STEP 17: SAMPLE CAR PRICE PREDICTION

sample_car = pd.DataFrame([{
    "km_driven": 50000,
    "car_age": 5,
    "fuel": "Petrol",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "brand": "Maruti"
}])

predicted_price = best_model.predict(sample_car)

print("\n========== SAMPLE CAR PREDICTION ==========")

print("Sample car details:")
print(sample_car)

print(
    "\nPredicted selling price:",
    round(predicted_price[0], 2)
)

print("\nNote: Price is in the same unit as the dataset.")

# STEP 18: PROJECT COMPLETED

print("\n====================================")
print("CAR PRICE PREDICTION COMPLETED")
print("====================================")

print("\nGenerated screenshot files:")

for file in sorted(os.listdir("screenshots")):
    print("-", file)

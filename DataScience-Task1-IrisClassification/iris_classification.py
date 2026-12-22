
# ============================================================
# OASIS INFOBYTE - DATA SCIENCE INTERNSHIP
# TASK 1: IRIS FLOWER CLASSIFICATION
# ============================================================

# STEP 1: IMPORT LIBRARIES

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# STEP 2: CREATE SCREENSHOTS FOLDER AUTOMATICALLY

os.makedirs("screenshots", exist_ok=True)

print("Screenshots folder is ready!")

# STEP 3: LOAD IRIS DATASET

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

df["species_name"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# STEP 4: DATASET INFORMATION

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== SPECIES COUNTS ==========")
print(df["species_name"].value_counts())

# STEP 5: EXPLORATORY DATA ANALYSIS

# Pairplot

pairplot = sns.pairplot(
    df,
    hue="species_name",
    vars=iris.feature_names
)

pairplot.fig.suptitle(
    "Iris Dataset - Pairplot",
    y=1.02
)

pairplot.savefig(
    "screenshots/iris_pairplot.png",
    bbox_inches="tight"
)

plt.close("all")

print("\nPairplot saved successfully!")

# Boxplots

plt.figure(figsize=(12, 8))

for index, column in enumerate(iris.feature_names, 1):

    plt.subplot(2, 2, index)

    sns.boxplot(
        data=df,
        x="species_name",
        y=column
    )

    plt.title(column)

plt.tight_layout()

plt.savefig(
    "screenshots/iris_boxplots.png",
    bbox_inches="tight"
)

plt.close("all")

print("Boxplots saved successfully!")

# STEP 6: SEPARATE INPUT AND OUTPUT

X = df[iris.feature_names]

y = df["species"]

print("\nInput features:", X.shape)
print("Target values:", y.shape)

# STEP 7: TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 8: CREATE MACHINE LEARNING MODELS

models = {

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=200)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

}

results = {}

# STEP 9: TRAIN AND EVALUATE MODELS

for model_name, model in models.items():

    print("\n====================================")
    print("MODEL:", model_name)
    print("====================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict results
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    results[model_name] = accuracy

    print(
        "\nAccuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    # Classification report
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=iris.target_names
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title(model_name + " Confusion Matrix")

    plt.xlabel("Predicted Species")

    plt.ylabel("Actual Species")

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"screenshots/{filename}_confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.close("all")

    print(model_name, "confusion matrix saved!")

# STEP 10: MODEL COMPARISON

print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():

    print(
        name,
        ":",
        round(accuracy * 100, 2),
        "%"
    )

best_model_name = max(
    results,
    key=results.get
)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# STEP 11: PREDICT NEW FLOWER

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=iris.feature_names
)

prediction = best_model.predict(new_flower)

predicted_species = iris.target_names[prediction[0]]

print("\n========== NEW FLOWER PREDICTION ==========")

print("Flower measurements:")
print(new_flower)

print("\nPredicted species:", predicted_species)

# STEP 12: PROJECT COMPLETED

print("\n====================================")
print("IRIS FLOWER CLASSIFICATION COMPLETED")
print("====================================")

print("\nAll graph images saved inside screenshots folder.")

print("\nGenerated files:")

for file in os.listdir("screenshots"):

    print("-", file)

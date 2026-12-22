
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# Step 1: Load dataset
print("Loading dataset...")

df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# Step 2: Check dataset
print("\nMissing values:")
print(df.isnull().sum())

print("\nSpam and Ham count:")
print(df["label"].value_counts())

# Step 3: Visualize dataset
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="label")
plt.title("Spam vs Ham Message Count")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.savefig("screenshots/message_distribution.png")
plt.close()

# Step 4: Convert labels into numerical values
df["label_number"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Step 5: Split data
X = df["message"]
y = df["label_number"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Step 6: Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Step 7: Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

print("\nModel training completed!")

# Step 8: Make predictions
y_pred = model.predict(X_test_vectorized)

# Step 9: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

# Step 10: Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)
plt.title("Email Spam Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("screenshots/confusion_matrix.png")
plt.close()

# Step 11: Test custom messages
def predict_message(message):
    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)[0]

    if prediction == 1:
        return "SPAM"
    else:
        return "HAM (Not Spam)"

print("\nCustom Message Testing:")

messages = [
    "Congratulations! You have won a free lottery. Claim now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! You have won a cash prize. Call now!",
    "Please send me the project report."
]

for message in messages:
    print("\nMessage:", message)
    print("Prediction:", predict_message(message))

# Step 12: Save trained model components
import joblib

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

print("\nScreenshots saved in screenshots folder.")
print("PROJECT COMPLETED SUCCESSFULLY!")

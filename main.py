
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv(
    "spam_email_dataset.csv",
    encoding="ISO-8859-1"
)

# Remove missing records
df = df.dropna(
    subset=["Subject", "Body", "Spam Label"]
).copy()

# Combine email subject and body
X = (
    df["Subject"].astype(str) + " " +
    df["Body"].astype(str)
)

# Target labels
y = df["Spam Label"].astype(int)

# Check labels
print("Dataset:", df.shape)
print("\nLabel distribution:")
print(y.value_counts())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=400,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train
model.fit(X_train_vectorized, y_train)

# Predict
y_pred = model.predict(X_test_vectorized)

# Evaluate
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved successfully!")

# Test new email
subject = input("\nEnter email subject: ")
body = input("Enter email body: ")

email = [subject + " " + body]

email_vectorized = vectorizer.transform(email)
prediction = model.predict(email_vectorized)

print("\nNew Email Prediction:")

if prediction[0] == 1:
    print("SPAM EMAIL")
else:
    print("HAM EMAIL")

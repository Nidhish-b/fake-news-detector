import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Fake News Detection Project Started")

# Load dataset files
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0   # 0 means Fake News
true["label"] = 1   # 1 means Real News

# Combine both datasets
data = pd.concat([fake, true], axis=0)

# Shuffle the data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Combine title and text into one content column
data["content"] = data["title"].astype(str) + " " + data["text"].astype(str)

# Features and target
X = data["content"]
y = data["label"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData prepared successfully")

# Convert text into numbers using TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("\nText converted into numbers successfully")

# Train model
model = LogisticRegression(max_iter=1000)

print("\nTraining model...")
model.fit(X_train_vectorized, y_train)

print("Model trained successfully")

# Save trained model and vectorizer
with open("fake_news_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("tfidf_vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("Model and vectorizer saved successfully")

# Make predictions
y_pred = model.predict(X_test_vectorized)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake News", "Real News"]))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(cm)

plt.title("Confusion Matrix - Fake News Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Fake News", "Real News"])
plt.yticks([0, 1], ["Fake News", "Real News"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()


# Custom prediction function
def predict_news(news_text):
    news_vectorized = vectorizer.transform([news_text])
    prediction = model.predict(news_vectorized)[0]
    probability = model.predict_proba(news_vectorized)[0]

    confidence = round(max(probability) * 100, 2)

    print("\nCustom News Prediction")
    print("----------------------")

    if prediction == 0:
        print("Prediction: Fake News")
    else:
        print("Prediction: Real News")

    print("Confidence:", confidence, "%")


# Interactive custom prediction
while True:
    user_news = input("\nEnter news text to check, or type 'exit' to stop:\n")

    if user_news.lower() == "exit":
        print("Program stopped.")
        break

    predict_news(user_news)
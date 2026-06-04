import pickle

# Load saved model and vectorizer
with open("fake_news_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("tfidf_vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


def predict_news(news_text):
    news_vectorized = vectorizer.transform([news_text])
    prediction = model.predict(news_vectorized)[0]
    probability = model.predict_proba(news_vectorized)[0]

    confidence = round(max(probability) * 100, 2)

    print("\nPrediction Result")
    print("-----------------")

    if prediction == 0:
        print("Prediction: Fake News")
    else:
        print("Prediction: Real News")

    print("Confidence:", confidence, "%")


while True:
    user_news = input("\nEnter news text to check, or type 'exit' to stop:\n")

    if user_news.lower() == "exit":
        print("Program stopped.")
        break

    predict_news(user_news)
from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

app = Flask(__name__)

MODEL_PATH = 'spam_model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

# Train model if not present
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    print("Training model...")

    # Load dataset
    df = pd.read_csv("sms_spam_dataset.csv", encoding='latin-1')
    df = df[['label', 'text']]
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Vectorize text
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['text'])
    y = df['label']

    # Train Naive Bayes model
    model = MultinomialNB()
    model.fit(X, y)

    # Save model and vectorizer
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
else:
    # Load model and vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    message = ""
    if request.method == "POST":
        message = request.form["message"]
        data = vectorizer.transform([message])
        prediction = model.predict(data)[0]
        result = "SPAM ❌" if prediction == 1 else "NOT SPAM ✅"
    return render_template("index.html", result=result, message=message)

if __name__ == "__main__":
    app.run(debug=True)
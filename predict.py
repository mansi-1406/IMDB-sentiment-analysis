
import joblib
import sys
import os

# Add the directory containing preprocess_text.py to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess_text import preprocess_text

# Define paths to your saved model and vectorizer
TFIDF_VECTORIZER_PATH = 'tfidf_vectorizer.pkl'
MODEL_PATH = 'logistic_regression_model.pkl'

class SentimentPredictor:
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self._load_artifacts()

    def _load_artifacts(self):
        try:
            self.vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
            self.model = joblib.load(MODEL_PATH)
            print("Model and vectorizer loaded successfully.")
        except FileNotFoundError:
            print(f"Error: Model or vectorizer file not found. Make sure '{TFIDF_VECTORIZER_PATH}' and '{MODEL_PATH}' are in the same directory.")
            sys.exit(1)

    def predict_sentiment(self, text):
        if not self.vectorizer or not self.model:
            print("Error: Model artifacts not loaded. Exiting.")
            sys.exit(1)

        # Preprocess the input text
        processed_tokens = preprocess_text(text)
        processed_text_str = ' '.join(processed_tokens)

        # Transform the preprocessed text using the loaded vectorizer
        text_tfidf = self.vectorizer.transform([processed_text_str])

        # Make a prediction
        prediction = self.model.predict(text_tfidf)
        probability = self.model.predict_proba(text_tfidf)

        # Return the predicted sentiment and its probability
        return prediction[0], max(probability[0])

if __name__ == "__main__":
    predictor = SentimentPredictor()

    # Example usage
    test_reviews = [
        "This movie was absolutely fantastic! I loved every moment.",
        "What a terrible film. I wasted two hours of my life.",
        "It was okay, not great but not bad either."
    ]

    for review in test_reviews:
        sentiment, prob = predictor.predict_sentiment(review)
        print(f"Review: '{review}'
Predicted Sentiment: {sentiment} (Probability: {prob:.4f})
")

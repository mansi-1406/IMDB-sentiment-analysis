
import streamlit as st
import joblib
import nltk
import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure NLTK resources are downloaded (this might take a moment the first time)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# --- Preprocessing Function (copied from preprocess_text.py for standalone app) ---
def preprocess_text(text):
    text = text.lower() # Convert to lowercase
    text = re.sub(r'https?://\S+|www\.\S+', '', text) # Remove URLs (escaped backslashes for regex literal)
    text = re.sub(r'<.*?>', '', text) # Remove HTML tags
    text = re.sub(r'\d+', '', text) # Remove numbers (escaped backslashes for regex literal)
    text = text.translate(str.maketrans('', '', string.punctuation)) # Remove punctuation
    tokens = word_tokenize(text) # Tokenize
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words] # Remove stopwords
    return tokens

# --- Load Model and Vectorizer ---
@st.cache_resource # Cache the loading of heavy resources
def load_model_artifacts():
    try:
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        model = joblib.load('logistic_regression_model.pkl')
        return vectorizer, model
    except FileNotFoundError:
        st.error("Error: Model or vectorizer file not found. Make sure 'tfidf_vectorizer.pkl' and 'logistic_regression_model.pkl' are in the same directory as this app.")
        st.stop()

vectorizer, model = load_model_artifacts()

# --- Streamlit App Layout ---
st.set_page_config(page_title="Sentiment Analysis App", page_icon="😊")
st.title("Movie Review Sentiment Analyzer")
st.markdown("Enter a movie review below to get its sentiment prediction (Positive or Negative).")

# Text input from user
user_input = st.text_area("Enter your movie review here:", "This movie was fantastic! I really enjoyed the plot and the acting.", height=150)

if st.button("Analyze Sentiment"):
    if user_input:
        # Preprocess the input text
        processed_tokens = preprocess_text(user_input)
        processed_text_str = ' '.join(processed_tokens)

        if not processed_text_str: # Handle cases where preprocessing results in empty string
            st.warning("The input text was too short or contained only stopwords/punctuation after preprocessing. Please enter a more substantial review.")
        else:
            # Transform the preprocessed text using the loaded vectorizer
            text_tfidf = vectorizer.transform([processed_text_str])

            # Make a prediction
            prediction = model.predict(text_tfidf)
            probability = model.predict_proba(text_tfidf)

            # Get sentiment and confidence
            predicted_sentiment = prediction[0]
            confidence = max(probability[0])

            st.write(f"## Predicted Sentiment: {predicted_sentiment.upper()}")
            st.write(f"Confidence: {confidence:.2%}")

            if predicted_sentiment == 'positive':
                st.success("😊 This review is likely POSITIVE!")
            else:
                st.error("😞 This review is likely NEGATIVE!")
    else:
        st.warning("Please enter some text to analyze.")

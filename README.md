# 🎬 IMDb Sentiment Analysis App

A Machine Learning-based web application that predicts whether a movie review is **Positive** or **Negative** using Natural Language Processing (NLP) and Logistic Regression.

## 🚀 Live Demo

Streamlit App: https://imdb-sentiment-analysis-9nur4xvvckpfes2pxzgltg.streamlit.app/

## 📌 Project Overview

This project performs sentiment analysis on IMDb movie reviews. Users can enter a movie review, and the application predicts whether the sentiment expressed in the review is positive or negative.

The project uses:

* Python
* Natural Language Processing (NLP)
* TF-IDF Vectorization
* Logistic Regression
* Streamlit

## ⚙️ Features

* Text preprocessing
* Stopword removal
* URL and punctuation removal
* TF-IDF feature extraction
* Sentiment prediction
* Interactive Streamlit interface

## 🛠️ Technologies Used

* Python
* Scikit-learn
* NLTK
* Pandas
* Joblib
* Streamlit

## 📂 Project Structure

```text
IMDB-sentiment-analysis/
│
├── app.py
├── predict.py
├── preprocess_text.py
├── logistic_regression_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## 🔄 Workflow

1. User enters a movie review.
2. Text is cleaned and preprocessed.
3. TF-IDF converts text into numerical features.
4. Logistic Regression predicts the sentiment.
5. Result is displayed as Positive or Negative.

## 📊 Machine Learning Pipeline

```text
IMDb Reviews
      ↓
Text Preprocessing
      ↓
Tokenization
      ↓
Stopword Removal
      ↓
TF-IDF Vectorization
      ↓
Logistic Regression
      ↓
Sentiment Prediction
```

## ▶️ How to Run Locally

### Clone the Repository

```bash
git clone https://github.com/mansi-1406/IMDB-sentiment-analysis.git
cd IMDB-sentiment-analysis
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

## 📈 Model Information

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF Vectorizer
* Task: Binary Sentiment Classification
* Output:

  * Positive 😊
  * Negative 😞

## 🎯 Future Improvements

* Add multiple machine learning models for comparison
* Display accuracy and evaluation metrics
* Add sentiment confidence visualization
* Support for multilingual reviews

## 👩‍💻 Author

**Mansi Shete**

B.Tech Computer Engineering Student

## 📜 License

This project is developed for educational and learning purposes.

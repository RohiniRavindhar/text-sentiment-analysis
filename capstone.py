# 1. TEXT PREPROCESSING
import sqlite3
import re                          # For cleaning text (remove symbols, punctuation)
import nltk                        # NLP toolkit for tokenization, stopwords, etc.
from nltk.corpus import stopwords  # Common words like "the", "is", "and"
from nltk.tokenize import word_tokenize  # Splits sentences into words

# Download necessary NLTK data files (only once)
nltk.download('punkt_tab')
nltk.download('stopwords')


def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    #tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

# Take user input
raw_text = input("Enter the statement: ")
clean_text = preprocess_text(raw_text)
print("Preprocessed Text:", clean_text)


# 2. SENTIMENT MODEL (BERT)
from transformers import pipeline   # Easy way to run models
import torch                        # Deep learning backend

# Explicitly specify the model to avoid warnings
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

'''def get_sentiment(text):
    result = sentiment_pipeline(text)[0]
    return result['label'], result['score']
    '''
def get_sentiment_three_class(text: str):
    if not text.strip():
        return "NEUTRAL", 0.0

    result = sentiment_pipeline(text)[0]
    label, score = result['label'], result['score']

    # Rule 1: If confidence is low (<0.65), call it Neutral
    if score < 0.65:
        return "NEUTRAL", score

    # Rule 2: If text contains balancing words, mark Neutral
    neutral_keywords = ["okay", "fine", "average", "acceptable", "nothing special", "not too bad", "not too good"]
    if any(word in text.lower() for word in neutral_keywords):
        return "NEUTRAL", score

    # Otherwise return model prediction
    return label, score


# Run sentiment analysis
label, score = get_sentiment_three_class(clean_text)
print(f"Sentiment: {label}, Confidence: {score:.2f}")

# 3. REAL-TIME API
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


app = FastAPI()

# Connect to SQLite (creates file if not exists)
conn = sqlite3.connect("sentiments.db", check_same_thread=False)
cursor = conn.cursor()

# Create table if not exists
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_text TEXT,
    preprocessed_text TEXT,
    sentiment TEXT,
    confidence REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

class Feedback(BaseModel):
    text: str

@app.post("/predict")
def predict(feedback: Feedback):
    clean_text = preprocess_text(feedback.text)
    label, score = get_sentiment_three_class(clean_text)

    cursor.execute("""
    INSERT INTO predictions (original_text, preprocessed_text, sentiment, confidence)
    VALUES (?, ?, ?, ?)
    """, (feedback.text, clean_text, label, round(score, 2)))
    conn.commit()

    return {
        "original_text": feedback.text,
        "preprocessed_text": clean_text,
        "sentiment": label,
        "confidence": round(score, 2)
    }

# Run with: uvicorn filename:app --reload

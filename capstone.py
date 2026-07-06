# 1. TEXT PREPROCESSING
import sqlite3
import re                          # Regular expressions for text cleaning
import nltk                        # NLP toolkit for tokenization
from nltk.corpus import stopwords  # stopwords list
from nltk.tokenize import word_tokenize  # tokenizer

# Download required NLTK resources
nltk.download('punkt_tab')
nltk.download('stopwords')


def preprocess_text(text):
    # convert to lower case
    text = text.lower()
    # Remove non-alphabetical characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = word_tokenize(text)
    # optioally remove stopwords
    #tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

# user input and preprocessing
raw_text = input("Enter the statement: ")
clean_text = preprocess_text(raw_text)
print("Preprocessed Text:", clean_text)


#sentiment model (DistilBERT)
from transformers import pipeline   # Easy way to run models
import torch                        # Deep learning backend

#Load sentiment analysis model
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

    # Rule 1:low confidence -> Neutral
    if score < 0.65:
        return "NEUTRAL", score

    # Rule 2:Neural Keywords
    neutral_keywords = ["okay", "fine", "average", "acceptable", "nothing special", "not too bad", "not too good"]
    if any(word in text.lower() for word in neutral_keywords):
        return "NEUTRAL", score

    # Otherwise return model prediction
    return label, score


# Run sentiment analysis
label, score = get_sentiment_three_class(clean_text)
print(f"Sentiment: {label}, Confidence: {score:.2f}")

# 3. Real tiem API
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


app = FastAPI()

# SQlite connection
conn = sqlite3.connect("sentiments.db", check_same_thread=False)
cursor = conn.cursor()

# Create predictions  table if not exists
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
#insert predictions into database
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

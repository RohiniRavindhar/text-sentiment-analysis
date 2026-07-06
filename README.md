# Text Sentiment Analysis API & Dashboard

Text sentiment analysis API and interactive dashboard built with FastAPI, SQLite, and Streamlit

This project performs sentiment analysis on text using a fine‑tuned DistilBERT model.  
It includes:
- Text preprocessing (cleaning, tokenization)
- Sentiment classification (Positive, Negative, Neutral)
- FastAPI backend for real‑time predictions
- SQLite database for storing results
- Streamlit dashboard for visualization

## ⚙️ Setup Instructions

1. Clone the repository

```git clone https://github.com/YOUR_USERNAME/text-sentiment-analysis.git
cd text-sentiment-analysis```


2. Install dependencies

```pip install -r requirements.txt```


3. Run the API

```uvicorn capstone:app --reload```

Open 'http://127.0.0.1:8000/docs' to test endpoints.

4. Run the Dashboard

```streamlit run dashboard.py```

## 🛠 Requirements
- Python 3.8+
- FastAPI
- Uvicorn
- NLTK
- Transformers
- Streamlit
- SQLite


## 🧪 Example Usage

Input:

"The laptop is average in performance."

Output:

{
  "sentiment": "NEUTRAL",
  "confidence": 0.97
}

Input:

"I love this phone!"
Output:

{
  "sentiment": "POSITIVE",
  "confidence": 0.98
}

Input:

"The service was terrible."

Output:

{
  "sentiment": "NEGATIVE",
  "confidence": 0.99
}

## 📊 Features
- Preprocessing pipeline with NLTK
- Three‑class sentiment classification (Positive, Negative, Neutral)
- REST API with FastAPI
- SQLite database logging
- Interactive Streamlit dashboard

---

##  Screenshots (Optional)

## 📜 License
This project is licensed under the [MIT License](LICENSE).


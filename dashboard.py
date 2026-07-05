import sqlite3
import pandas as pd
import streamlit as st

# Connect to database
conn = sqlite3.connect("sentiments.db")
df = pd.read_sql_query("SELECT * FROM predictions", conn)

st.title("📊 Sentiment Dashboard")

# Show raw data
st.subheader("All Predictions")
st.dataframe(df)

# Count sentiment distribution
st.subheader("Sentiment Distribution")
sentiment_counts = df['sentiment'].value_counts()
st.bar_chart(sentiment_counts)

# Trend over time
st.subheader("Trend Over Time")
df['timestamp'] = pd.to_datetime(df['timestamp'])
trend = df.groupby([df['timestamp'].dt.date, 'sentiment']).size().unstack(fill_value=0)
st.line_chart(trend)

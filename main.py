import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import os

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Twitter Sentiment Analysis (LSTM)",
    page_icon="🐦",
    layout="centered"
)

# -----------------------------
# Load Model & Tokenizer
# -----------------------------
@st.cache_resource
def load_lstm_model():
    model_path = r"models\best_model.keras"  # your LSTM model
    if not os.path.exists(model_path):
        st.error("Model file not found.")
        st.stop()
    return tf.keras.models.load_model(model_path)

@st.cache_resource
def load_tokenizer():
    tokenizer_path = r"models\tokenizer.pkl"  # your tokenizer file
    if not os.path.exists(tokenizer_path):
        st.error("Tokenizer file not found.")
        st.stop()
    with open(tokenizer_path, "rb") as handle:
        return pickle.load(handle)

model = load_lstm_model()
tokenizer = load_tokenizer()

# Max length used in training
MAXLEN = 25  # update to match your training

# Sentiment classes in correct order
CLASSES = ["Negative", "Neutral", "Positive"]  # update if needed

# -----------------------------
# App UI
# -----------------------------
st.title("🐦 Twitter Sentiment Analysis (LSTM Model)")
st.markdown("### Predict sentiment for any tweet instantly!")

tweet_text = st.text_area(
    "Enter a tweet:",
    placeholder="Type or paste a tweet here..."
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Analyze Sentiment", type="primary"):
    if tweet_text.strip():
        # Preprocess input
        seq = tokenizer.texts_to_sequences([tweet_text])
        padded = pad_sequences(seq, maxlen=MAXLEN, padding="post", truncating="post")

        # Predict
        prediction = model.predict(padded)[0]  # softmax output
        idx = np.argmax(prediction)
        sentiment = CLASSES[idx]
        confidence = prediction[idx]

        # Show results
        st.subheader(f"Predicted Sentiment: {sentiment}")
        st.write(f"Confidence: {confidence:.2f}")

        # Show probability chart
        st.markdown("#### Confidence Scores")
        prob_dict = {CLASSES[i]: float(prediction[i]) for i in range(len(CLASSES))}
        st.bar_chart(prob_dict)

    else:
        st.warning("Please enter a tweet before analyzing.")

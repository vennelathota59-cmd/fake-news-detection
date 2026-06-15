import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

@st.cache_resource
def load_model():
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real])
    data = data[["text", "label"]]

    X = data["text"]
    y = data["label"]

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model, vectorizer

model, vectorizer = load_model()

st.title("📰 Fake News Detection")

news = st.text_area("Enter News Text")

if st.button("Check"):
    if news.strip():
        news_vector = vectorizer.transform([news])
        result = model.predict(news_vector)

        if result[0] == 1:
            st.success("REAL NEWS ✅")
        else:
            st.error("FAKE NEWS ❌")
    else:
        st.warning("Please enter some news text.")
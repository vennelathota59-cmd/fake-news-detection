"""
Model training module for fake news detection
"""

import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
from config import PROCESSED_DATA_PATH, MODEL_DIR, TFIDF_MODEL_PATH, CLASSIFIER_MODEL_PATH, TEST_SIZE, RANDOM_STATE, MAX_FEATURES
from data_loader import prepare_and_save_data


def load_processed_data():
    """Load preprocessed data"""
    if not os.path.exists(PROCESSED_DATA_PATH):
        print("Processed data not found. Creating it now...")
        df = prepare_and_save_data()
    else:
        df = pd.read_csv(PROCESSED_DATA_PATH)
    
    return df


def train_model():
    """
    Train fake news detection model
    """
    # Create models directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load data
    print("Loading processed data...")
    df = load_processed_data()
    
    X = df['cleaned_text']
    y = df['label']
    
    # Split data
    print(f"\nSplitting data (test size: {TEST_SIZE})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Vectorize text using TF-IDF
    print("\nVectorizing text using TF-IDF...")
    tfidf = TfidfVectorizer(
        max_features=MAX_FEATURES,
        stop_words='english',
        ngram_range=(1, 2)
    )
    
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print(f"TF-IDF features shape: {X_train_tfidf.shape}")
    
    # Train Logistic Regression model
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train_tfidf, y_train)
    
    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_test_tfidf)
    
    # Evaluate model
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'True']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save models
    print("\nSaving models...")
    joblib.dump(tfidf, TFIDF_MODEL_PATH)
    joblib.dump(model, CLASSIFIER_MODEL_PATH)
    print(f"TF-IDF vectorizer saved to: {TFIDF_MODEL_PATH}")
    print(f"Classifier model saved to: {CLASSIFIER_MODEL_PATH}")
    
    return model, tfidf, y_test, y_pred


def predict_news(text, tfidf_model=None, classifier_model=None):
    """
    Predict if a news article is fake or true
    
    Args:
        text: News article text
        tfidf_model: Loaded TF-IDF vectorizer
        classifier_model: Loaded classifier model
    
    Returns:
        Prediction (0 for fake, 1 for true) and confidence
    """
    if tfidf_model is None:
        tfidf_model = joblib.load(TFIDF_MODEL_PATH)
    
    if classifier_model is None:
        classifier_model = joblib.load(CLASSIFIER_MODEL_PATH)
    
    # Vectorize input text
    text_tfidf = tfidf_model.transform([text])
    
    # Make prediction
    prediction = classifier_model.predict(text_tfidf)[0]
    confidence = classifier_model.predict_proba(text_tfidf)[0]
    
    return prediction, confidence


if __name__ == "__main__":
    train_model()

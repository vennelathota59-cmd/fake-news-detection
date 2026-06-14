"""
Configuration settings for fake news detection project
"""

import os

# Data paths
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FAKE_DATA_PATH = os.path.join(DATA_DIR, 'Fake.csv')
TRUE_DATA_PATH = os.path.join(DATA_DIR, 'True.csv')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed_data.csv')

# Model paths
MODEL_DIR = os.path.join(DATA_DIR, 'models')
TFIDF_MODEL_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
CLASSIFIER_MODEL_PATH = os.path.join(MODEL_DIR, 'classifier_model.pkl')

# Model parameters
MAX_FEATURES = 5000
MAX_DF = 0.8
MIN_DF = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42

# NLTK data
NLTK_STOPWORDS = True

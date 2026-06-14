"""
Data loading and preprocessing module
"""

import pandas as pd
import numpy as np
from config import FAKE_DATA_PATH, TRUE_DATA_PATH, PROCESSED_DATA_PATH
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


def load_data():
    """
    Load fake and true news data from CSV files
    Returns: Combined DataFrame with label column
    """
    print("Loading fake news data...")
    fake_df = pd.read_csv(FAKE_DATA_PATH)
    fake_df['label'] = 0  # 0 for fake news
    
    print("Loading true news data...")
    true_df = pd.read_csv(TRUE_DATA_PATH)
    true_df['label'] = 1  # 1 for true news
    
    # Combine datasets
    combined_df = pd.concat([fake_df, true_df], ignore_index=True)
    print(f"Total samples: {len(combined_df)}")
    print(f"Fake news samples: {len(fake_df)}")
    print(f"True news samples: {len(true_df)}")
    
    return combined_df


def clean_text(text):
    """
    Clean and preprocess text data
    """
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_data(df, text_column='text'):
    """
    Preprocess the dataframe
    """
    print("Preprocessing data...")
    
    # Handle missing values
    df = df.dropna(subset=[text_column, 'label'])
    
    # Clean text
    df['cleaned_text'] = df[text_column].apply(clean_text)
    
    # Remove empty texts
    df = df[df['cleaned_text'].str.len() > 0]
    
    print(f"Samples after preprocessing: {len(df)}")
    
    return df


def prepare_and_save_data():
    """
    Load, preprocess and save data
    """
    # Load raw data
    df = load_data()
    
    # Display basic info
    print("\nDataset Info:")
    print(df.columns.tolist())
    print(f"Shape: {df.shape}")
    
    # Use 'text' column if available, otherwise try 'content' or first text-like column
    text_col = None
    for col in ['text', 'content', 'body', 'article']:
        if col in df.columns:
            text_col = col
            break
    
    if text_col is None:
        # Use the first string column
        text_col = df.select_dtypes(include='object').columns[0]
    
    print(f"Using '{text_col}' column for text analysis")
    
    # Preprocess
    df = preprocess_data(df, text_column=text_col)
    
    # Save processed data
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\nProcessed data saved to: {PROCESSED_DATA_PATH}")
    
    return df


if __name__ == "__main__":
    prepare_and_save_data()

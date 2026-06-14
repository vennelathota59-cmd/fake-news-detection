# Fake News Detection Project

A machine learning project to detect and classify fake news articles using Natural Language Processing (NLP) and classification algorithms.

## Project Overview

This system uses TF-IDF vectorization combined with Logistic Regression to classify news articles as either **FAKE** or **TRUE**.

### Dataset
- **Fake.csv**: Collection of fake news articles
- **True.csv**: Collection of authentic news articles

## Project Structure

```
fake_news_detection/
├── Fake.csv                 # Fake news dataset
├── True.csv                 # True news dataset
├── requirements.txt         # Python dependencies
├── config.py               # Configuration settings
├── data_loader.py          # Data loading and preprocessing
├── model_trainer.py        # Model training and evaluation
├── app.py                  # Main application interface
├── processed_data.csv      # Generated: processed dataset
└── models/                 # Generated: saved models
    ├── tfidf_vectorizer.pkl
    └── classifier_model.pkl
```

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- pandas: Data manipulation
- scikit-learn: Machine learning
- nltk: Natural language processing
- matplotlib & seaborn: Visualization

### 2. Download NLTK Data

The required NLTK data will be automatically downloaded when you run the scripts for the first time.

## Quick Start

### Step 1: Prepare Data

```bash
python data_loader.py
```

This will:
- Load Fake.csv and True.csv
- Clean and preprocess the text
- Save processed data to processed_data.csv

### Step 2: Train Model

```bash
python model_trainer.py
```

This will:
- Load processed data
- Split into training (80%) and testing (20%) sets
- Train a TF-IDF + Logistic Regression model
- Display performance metrics (Accuracy, Precision, Recall, F1-Score)
- Save models to the `models/` directory

### Step 3: Run Application

```bash
python app.py
```

The interactive application allows you to:
- Analyze individual news articles
- Batch process text files
- Get confidence scores for predictions

## How It Works

### 1. **Data Preprocessing**
   - Text cleaning (lowercase, remove URLs, special characters)
   - Stop word removal
   - Tokenization

### 2. **Feature Extraction**
   - TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
   - Converts text to numerical features
   - Uses unigrams and bigrams

### 3. **Classification**
   - Logistic Regression classifier
   - Binary classification: Fake (0) or True (1)
   - Provides confidence scores

## Configuration

Edit `config.py` to customize:

```python
MAX_FEATURES = 5000        # Maximum TF-IDF features
MAX_DF = 0.8              # Maximum document frequency
MIN_DF = 2                # Minimum document frequency
TEST_SIZE = 0.2           # Test set proportion
RANDOM_STATE = 42         # Random seed for reproducibility
```

## Performance Metrics

After training, you'll see:
- **Accuracy**: Overall correctness
- **Precision**: False positives rate
- **Recall**: False negatives rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: True/False positives and negatives

## Example Usage

```python
from app import analyze_news, load_models

# Load models
tfidf, classifier = load_models()

# Analyze news
text = "Breaking news: Scientists discover new treatment..."
result = analyze_news(text, tfidf, classifier)

print(f"Prediction: {result['prediction']}")
print(f"Fake Confidence: {result['fake_confidence']:.2f}%")
print(f"True Confidence: {result['true_confidence']:.2f}%")
```

## File Descriptions

| File | Purpose |
|------|---------|
| `config.py` | Central configuration for paths and parameters |
| `data_loader.py` | Load, clean, and preprocess raw data |
| `model_trainer.py` | Train and evaluate the ML model |
| `app.py` | Interactive application for predictions |
| `requirements.txt` | Python package dependencies |

## Troubleshooting

**Issue**: "Processed data not found"
- Run `python data_loader.py` first to generate processed data

**Issue**: "Models not found"
- Run `python model_trainer.py` to train and save models

**Issue**: Memory errors with large datasets
- Reduce `MAX_FEATURES` in `config.py`
- Process data in batches

## Future Improvements

- Add more sophisticated models (SVM, Random Forest, Neural Networks)
- Implement ensemble methods
- Add real-time API endpoints
- Improve feature engineering
- Add cross-validation
- Deploy as web service

## Requirements

- Python 3.7+
- See `requirements.txt` for package versions

## License

This project is open source and available for educational purposes.

## Author

Fake News Detection Project

---

**Note**: This is a machine learning project for educational purposes. Always verify information through multiple reliable sources.

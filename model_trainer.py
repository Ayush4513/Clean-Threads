"""
Model Trainer Script for Spam Classifier
Trains a Naive Bayes classifier on SMS Spam Collection dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import re
import os

def download_sms_spam_dataset():
    """
    Downloads the SMS Spam Collection dataset from UCI ML Repository
    Returns the dataset as a pandas DataFrame
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    
    try:
        # Try to download the dataset
        import urllib.request
        import zipfile
        import io
        
        print("Downloading SMS Spam Collection dataset...")
        response = urllib.request.urlopen(url)
        zip_file = zipfile.ZipFile(io.BytesIO(response.read()))
        
        # Extract the SMSSpamCollection file
        data_file = zip_file.read('SMSSpamCollection')
        
        # Parse the data
        lines = data_file.decode('utf-8', errors='ignore').split('\n')
        data = []
        labels = []
        
        for line in lines:
            if line.strip():
                parts = line.split('\t', 1)
                if len(parts) == 2:
                    labels.append(parts[0])
                    data.append(parts[1])
        
        df = pd.DataFrame({'label': labels, 'text': data})
        print(f"Downloaded {len(df)} messages")
        return df
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Creating a sample dataset for demonstration...")
        # Fallback: Create a small sample dataset
        sample_data = {
            'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'ham', 'spam', 'ham'] * 100,
            'text': [
                'Hey, how are you doing today?',
                'WINNER!! You have won a $1000 prize! Click here to claim.',
                'Thanks for the update, see you tomorrow.',
                'URGENT: Your account will be suspended. Click now to verify.',
                'Can we meet at 3pm?',
                'Free entry in 2 a wkly comp to win FA Cup final tkts',
                'I will call you later.',
                'Sounds good, thanks!',
                'Congratulations! You have been selected for a free iPhone!',
                'See you at the meeting.'
            ] * 100
        }
        return pd.DataFrame(sample_data)

def preprocess_text(text):
    """
    Clean and preprocess text:
    - Convert to lowercase
    - Remove punctuation
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation (keep alphanumeric and spaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def train_model():
    """
    Main function to train the spam classifier model
    """
    print("=" * 50)
    print("Spam Classifier Model Training")
    print("=" * 50)
    
    # Load or download dataset
    print("\n1. Loading dataset...")
    df = download_sms_spam_dataset()
    
    # Preprocess the text
    print("\n2. Preprocessing text data...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Remove empty texts
    df = df[df['cleaned_text'].str.len() > 0]
    
    # Map labels: 'spam' -> 1, 'ham' -> 0
    df['label_encoded'] = df['label'].map({'spam': 1, 'ham': 0})
    
    # Check if we have both classes
    print(f"\nDataset statistics:")
    print(f"  Total messages: {len(df)}")
    print(f"  Spam messages: {df['label_encoded'].sum()}")
    print(f"  Ham messages: {len(df) - df['label_encoded'].sum()}")
    
    # Split data
    print("\n3. Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'],
        df['label_encoded'],
        test_size=0.2,
        random_state=42,
        stratify=df['label_encoded']
    )
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Create pipeline with TF-IDF vectorization and Naive Bayes
    print("\n4. Creating model pipeline...")
    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ('nb', MultinomialNB(alpha=1.0))
    ])
    
    # Train the model
    print("\n5. Training model...")
    model.fit(X_train, y_train)
    
    # Evaluate the model
    print("\n6. Evaluating model...")
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"  Training accuracy: {train_score:.4f}")
    print(f"  Test accuracy: {test_score:.4f}")
    
    # Save the model
    print("\n7. Saving model...")
    model_path = 'spam_classifier_model.pkl'
    joblib.dump(model, model_path)
    print(f"  Model saved to: {model_path}")
    
    # Test the model with a few examples
    print("\n8. Testing model with sample predictions...")
    test_samples = [
        "WINNER!! You have won a $1000 prize! Click here to claim.",
        "Hey, how are you doing today?",
        "URGENT: Your account will be suspended. Click now to verify.",
        "Thanks for the update, see you tomorrow."
    ]
    
    for sample in test_samples:
        cleaned = preprocess_text(sample)
        prediction = model.predict([cleaned])[0]
        proba = model.predict_proba([cleaned])[0]
        label = "Spam" if prediction == 1 else "Ham"
        confidence = proba[prediction] * 100
        print(f"\n  Text: {sample[:50]}...")
        print(f"  Prediction: {label} (Confidence: {confidence:.2f}%)")
    
    print("\n" + "=" * 50)
    print("Model training completed successfully!")
    print("=" * 50)
    
    return model

if __name__ == "__main__":
    train_model()


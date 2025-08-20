import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def create_sentiment_labels(self, df, rating_column='Rating'):
        """Create binary sentiment labels from ratings"""
        # Assuming ratings are 1-5, where 4-5 is positive, 1-2 is negative, 3 is neutral (removed)
        df = df[df[rating_column].isin([1, 2, 4, 5])].copy()
        df['sentiment'] = (df[rating_column] >= 4).astype(int)
        return df
    
    def prepare_data(self, df, text_column='ReviewText', rating_column='Rating'):
        """Prepare data for sentiment analysis"""
        # Create sentiment labels
        df_processed = self.create_sentiment_labels(df, rating_column)
        
        # Preprocess text
        df_processed['clean_text'] = df_processed[text_column].apply(self.preprocess_text)
        
        # Remove empty texts
        df_processed = df_processed[df_processed['clean_text'].str.len() > 0]
        
        # Vectorize text
        X = self.vectorizer.fit_transform(df_processed['clean_text'])
        y = df_processed['sentiment']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train, y_train, model_type='logistic'):
        """Train a sentiment analysis model"""
        if model_type == 'logistic':
            model = LogisticRegression(max_iter=1000)
        elif model_type == 'naive_bayes':
            model = MultinomialNB()
        else:
            raise ValueError("Model type must be 'logistic' or 'naive_bayes'")
        
        model.fit(X_train, y_train)
        return model
    
    def evaluate_model(self, model, X_test, y_test):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return results

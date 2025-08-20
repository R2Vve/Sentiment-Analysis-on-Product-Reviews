import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

class WordFrequencyAnalyzer:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Clean and preprocess text for word frequency analysis"""
        if pd.isna(text):
            return []
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = text.split()
        
        # Remove stopwords and short words
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        return tokens
    
    def analyze_word_frequency(self, df, text_column='ReviewText', sentiment_column='sentiment'):
        """Analyze word frequency for positive and negative sentiments"""
        positive_texts = df[df[sentiment_column] == 1][text_column]
        negative_texts = df[df[sentiment_column] == 0][text_column]
        
        # Process positive texts
        positive_words = []
        for text in positive_texts:
            positive_words.extend(self.preprocess_text(text))
        
        # Process negative texts
        negative_words = []
        for text in negative_texts:
            negative_words.extend(self.preprocess_text(text))
        
        # Count word frequencies
        positive_freq = Counter(positive_words)
        negative_freq = Counter(negative_words)
        
        return positive_freq, negative_freq
    
    def plot_word_frequency(self, word_freq, title, top_n=20, save_path=None):
        """Plot word frequency bar chart"""
        top_words = word_freq.most_common(top_n)
        words, counts = zip(*top_words)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(words)), counts)
        plt.yticks(range(len(words)), words)
        plt.xlabel('Frequency')
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()
    
    def create_wordcloud(self, word_freq, title, save_path=None):
        """Create and display word cloud"""
        if not word_freq:
            print(f"No words found for {title}")
            return
        
        wordcloud = WordCloud(
            width=1600, 
            height=800, 
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate_from_frequencies(word_freq)
        
        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, pad=20, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()
    
    def compare_sentiments(self, positive_freq, negative_freq, top_n=15):
        """Compare word frequencies between positive and negative sentiments"""
        # Get top words for each sentiment
        top_positive = dict(positive_freq.most_common(top_n))
        top_negative = dict(negative_freq.most_common(top_n))
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
        
        # Positive words
        words_pos = list(top_positive.keys())
        counts_pos = list(top_positive.values())
        ax1.barh(range(len(words_pos)), counts_pos, color='green', alpha=0.7)
        ax1.set_yticks(range(len(words_pos)))
        ax1.set_yticklabels(words_pos)
        ax1.set_xlabel('Frequency')
        ax1.set_title('Most Common Words in Positive Reviews')
        ax1.invert_yaxis()
        
        # Negative words
        words_neg = list(top_negative.keys())
        counts_neg = list(top_negative.values())
        ax2.barh(range(len(words_neg)), counts_neg, color='red', alpha=0.7)
        ax2.set_yticks(range(len(words_neg)))
        ax2.set_yticklabels(words_neg)
        ax2.set_xlabel('Frequency')
        ax2.set_title('Most Common Words in Negative Reviews')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        plt.show()
    
    def get_sentiment_specific_words(self, positive_freq, negative_freq, min_ratio=2.0):
        """Find words that are more common in one sentiment than the other"""
        all_words = set(positive_freq.keys()) | set(negative_freq.keys())
        
        positive_specific = {}
        negative_specific = {}
        
        for word in all_words:
            pos_count = positive_freq.get(word, 0)
            neg_count = negative_freq.get(word, 0)
            
            if pos_count > 0 and neg_count > 0:
                ratio = pos_count / neg_count
                if ratio >= min_ratio:
                    positive_specific[word] = pos_count
                elif 1/ratio >= min_ratio:
                    negative_specific[word] = neg_count
        
        return positive_specific, negative_specific

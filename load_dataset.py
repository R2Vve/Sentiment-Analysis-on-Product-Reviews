import os
import pandas as pd
import numpy as np
from pathlib import Path

def load_amazon_reviews():
    """Load Amazon reviews dataset from Reviews.csv"""
    print("Loading Amazon reviews from Reviews.csv...")
    
    # Load the dataset
    try:
        df = pd.read_csv('Reviews.csv')
    except Exception as e:
        raise Exception(f"Error loading Reviews.csv: {str(e)}")
    
    # Map column names to our expected format
    column_mapping = {
        'Score': 'Rating',
        'Text': 'ReviewText'
    }
    
    # Rename columns
    df = df.rename(columns=column_mapping)
    
    # Ensure required columns exist
    required_columns = ['Rating', 'ReviewText']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataset")
    
    # Convert Rating to numeric if it isn't already
    df['Rating'] = pd.to_numeric(df['Rating'])
    
    print(f"Dataset loaded successfully with {len(df)} reviews")
    return df

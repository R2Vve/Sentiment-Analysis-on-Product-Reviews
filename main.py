from load_dataset import load_amazon_reviews
from sentiment_analyzer import SentimentAnalyzer
from word_frequency_analyzer import WordFrequencyAnalyzer
from model_comparison import ModelComparison
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import os

def main():
    try:
        # Load the dataset
        print("Loading Amazon reviews dataset...")
        df = load_amazon_reviews()
        
        # Create output directory
        output_dir = 'sentiment_analysis_results'
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize analyzers
        print("Initializing analyzers...")
        sentiment_analyzer = SentimentAnalyzer()
        word_analyzer = WordFrequencyAnalyzer()
        model_comparison = ModelComparison()
        
        # Prepare and analyze data
        print("Preparing data for analysis...")
        X_train, X_test, y_train, y_test = sentiment_analyzer.prepare_data(df)
        
        # Train and evaluate models
        print("Training and evaluating models...")
        model_comparison.train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # Display model comparison results
        print("\n=== Model Performance Comparison ===")
        for model_name, results in model_comparison.results.items():
            print(f"\n{model_name}:")
            print(f"Accuracy: {results['accuracy']:.4f}")
            print("Classification Report:")
            print(results['classification_report'])
        
        # Plot and save model comparison
        print("Creating visualizations...")
        model_comparison.plot_comparison(save_path=f"{output_dir}/model_accuracy_comparison.png")
        model_comparison.plot_confusion_matrices(save_path=f"{output_dir}/confusion_matrices.png")
        
        # Create a dataset with sentiment labels for word frequency analysis
        df_with_sentiment = sentiment_analyzer.create_sentiment_labels(df)
        df_with_sentiment['clean_text'] = df_with_sentiment['ReviewText'].apply(sentiment_analyzer.preprocess_text)
        df_with_sentiment = df_with_sentiment[df_with_sentiment['clean_text'].str.len() > 0]
        
        # Perform word frequency analysis
        print("Performing word frequency analysis...")
        positive_freq, negative_freq = word_analyzer.analyze_word_frequency(df_with_sentiment)
        
        # Create and save word frequency visualizations
        word_analyzer.plot_word_frequency(
            positive_freq, 
            "Most Common Words in Positive Reviews",
            save_path=f"{output_dir}/positive_word_frequency.png"
        )
        word_analyzer.plot_word_frequency(
            negative_freq, 
            "Most Common Words in Negative Reviews",
            save_path=f"{output_dir}/negative_word_frequency.png"
        )
        
        # Create and save word clouds
        word_analyzer.create_wordcloud(
            positive_freq, 
            "Positive Reviews Word Cloud",
            save_path=f"{output_dir}/positive_wordcloud.png"
        )
        word_analyzer.create_wordcloud(
            negative_freq, 
            "Negative Reviews Word Cloud",
            save_path=f"{output_dir}/negative_wordcloud.png"
        )
        
        # Save word frequencies to file
        with open(f"{output_dir}/word_frequencies.txt", "w", encoding='utf-8') as f:
            f.write("Most Common Words in Positive Reviews:\n")
            for word, freq in positive_freq.most_common(50):
                f.write(f"{word}: {freq}\n")
            f.write("\nMost Common Words in Negative Reviews:\n")
            for word, freq in negative_freq.most_common(50):
                f.write(f"{word}: {freq}\n")
        
        # Find sentiment-specific words
        pos_specific, neg_specific = word_analyzer.get_sentiment_specific_words(positive_freq, negative_freq)
        
        print(f"\nWords more common in positive reviews: {list(pos_specific.keys())[:10]}")
        print(f"Words more common in negative reviews: {list(neg_specific.keys())[:10]}")
        
        print(f"\nAnalysis complete! Results saved in {output_dir}/")
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
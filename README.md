# Sentiment Analysis on Product Reviews

This project analyzes sentiment in Amazon product reviews, classifies them as positive or negative, and extracts insights about the vocabulary used in different sentiment categories.

## Overview

This sentiment analysis system processes a large dataset of Amazon product reviews to:
1. Classify review sentiment using machine learning models
2. Compare performance of different classification algorithms
3. Analyze word frequency patterns in positive and negative reviews
4. Generate visualizations of the results

## Dataset

The project uses the Amazon Reviews dataset (~568,000 reviews) which contains:
- Product ratings (1-5 stars)
- Review text
- Other metadata

Note: Due to its large size, the Reviews.csv file is not included in the repository. You need to obtain this file separately and place it in the project root directory.

## Features

- **Sentiment Classification**: Uses machine learning to classify reviews as positive or negative
- **Model Comparison**: Compares performance of Logistic Regression and Naive Bayes models
- **Word Frequency Analysis**: Identifies the most common words in positive and negative reviews
- **Visualizations**: Generates word clouds, frequency charts, and model performance visualizations

## Results

The analysis shows:
- Logistic Regression achieves 92.62% accuracy in sentiment classification
- Naive Bayes achieves 88.18% accuracy
- Distinct vocabulary patterns between positive and negative reviews
- Visual representations of the most significant words in each sentiment category

## Project Structure

```
├── load_dataset.py            # Loads and preprocesses the Amazon review dataset
├── sentiment_analyzer.py      # Contains the SentimentAnalyzer class for text classification
├── word_frequency_analyzer.py # Analyzes word frequencies in positive/negative reviews
├── model_comparison.py        # Compares performance of different classification models
├── save_metrics.py            # Utilities for saving analysis results
├── main.py                    # Main script to run the complete analysis pipeline
├── requirements.txt           # Project dependencies
└── sentiment_analysis_results/ # Output directory for analysis results
    ├── classification_report.txt     # Detailed model performance metrics
    ├── confusion_matrices.png        # Confusion matrices visualization
    ├── model_accuracy_comparison.png # Chart comparing model accuracies
    ├── negative_wordcloud.png        # Word cloud for negative reviews
    ├── negative_word_frequency.png   # Bar chart of negative review word frequencies
    ├── positive_wordcloud.png        # Word cloud for positive reviews
    ├── positive_word_frequency.png   # Bar chart of positive review word frequencies
    └── word_frequencies.txt          # Text report of word frequencies by sentiment
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/R2Vve/Sentiment-Analysis-on-Product-Reviews.git
cd Sentiment-Analysis-on-Product-Reviews
```

2. Create and activate a virtual environment (optional but recommended):
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
```

3. Install the required dependencies:
```bash
pip install -r requirements.txt
```

4. Download the Reviews.csv file and place it in the project root directory

## Usage

Run the main script to perform the complete analysis:

```bash
python main.py
```

This will:
1. Load and preprocess the Amazon reviews dataset
2. Train and evaluate sentiment classification models
3. Perform word frequency analysis
4. Generate visualizations
5. Save results to the `sentiment_analysis_results` directory

## Technologies Used

- Python 3
- pandas, numpy: Data manipulation
- scikit-learn: Machine learning models
- NLTK: Natural language processing
- matplotlib, seaborn: Data visualization
- wordcloud: Word cloud generation

## License

This project is open source and available under the [MIT License](LICENSE).

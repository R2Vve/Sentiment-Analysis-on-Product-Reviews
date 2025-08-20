from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class ModelComparison:
    def __init__(self):
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Naive Bayes': MultinomialNB()
        }
        self.results = {}
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate both models
        """
        for name, model in self.models.items():
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Store results
            self.results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'classification_report': classification_report(y_test, y_pred)
            }
    
    def plot_comparison(self, save_path=None):
        """
        Create visualizations comparing model performance
        """
        # Accuracy comparison
        accuracies = [self.results[model]['accuracy'] for model in self.models.keys()]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(self.models.keys(), accuracies)
        plt.title('Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()
        
    def plot_confusion_matrices(self, save_path=None):
        """
        Plot confusion matrices for both models
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        for idx, (name, results) in enumerate(self.results.items()):
            sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', ax=axes[idx], cmap='Blues')
            axes[idx].set_title(f'{name} Confusion Matrix')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()
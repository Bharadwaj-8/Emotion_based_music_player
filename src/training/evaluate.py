"""
Evaluation script for trained emotion recognition model
"""

import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.data_loader import EmotionDataLoader
from models.cnn_mlp_model import CNNMLPModel, LightweightCNNMLP  # Import your new model

class ModelEvaluator:
    """Evaluate trained emotion recognition model"""
    
    def __init__(self, model_path, config_path='config/model_config.yaml', model_type='full'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_path = model_path
        self.model_type = model_type
        self.emotions = self.config['model']['emotions']
        self.num_classes = len(self.emotions)
        
        # Load the model architecture and weights
        self.model = self.load_model()
        
        # Load data
        self.data_loader = EmotionDataLoader(config_path)
    
    def load_model(self):
        """Load model architecture and weights"""
        # Create model instance based on type
        if self.model_type == 'lightweight':
            model_instance = LightweightCNNMLP()
        else:  # full model
            model_instance = CNNMLPModel()
        
        # Build the model architecture
        model_instance.build_model()
        
        # Load weights
        model_instance.model.load_weights(self.model_path)
        
        print(f"✅ Model loaded from {self.model_path}")
        print(f"   Model type: {self.model_type}")
        print(f"   Input shape: {model_instance.model.input_shape}")
        print(f"   Output shape: {model_instance.model.output_shape}")
        
        return model_instance.model
    
    def load_test_data(self):
        """Load test data (validation set)"""
        (_, _), (self.X_test, self.y_test) = self.data_loader.prepare_data()
        print(f"📊 Test data loaded: {self.X_test.shape[0]} samples")
        return self.X_test, self.y_test
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X, verbose=0)
    
    def get_predictions(self):
        """Get predictions for test data"""
        y_pred_proba = self.predict(self.X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(self.y_test, axis=1)
        
        return y_true, y_pred, y_pred_proba
    
    def classification_report(self, y_true, y_pred):
        """Generate classification report"""
        report = classification_report(
            y_true, y_pred, 
            target_names=self.emotions,
            output_dict=True
        )
        
        print("\n" + "="*60)
        print("📊 CLASSIFICATION REPORT")
        print("="*60)
        
        # Print formatted report
        for emotion in self.emotions:
            if emotion in report:
                print(f"\n{emotion.upper()}:")
                print(f"  Precision: {report[emotion]['precision']:.4f}")
                print(f"  Recall: {report[emotion]['recall']:.4f}")
                print(f"  F1-Score: {report[emotion]['f1-score']:.4f}")
                print(f"  Support: {report[emotion]['support']}")
        
        print(f"\n📈 Accuracy: {report['accuracy']:.4f}")
        print(f"📊 Macro Avg F1: {report['macro avg']['f1-score']:.4f}")
        print(f"📊 Weighted Avg F1: {report['weighted avg']['f1-score']:.4f}")
        
        return report
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.emotions,
                   yticklabels=self.emotions)
        plt.title('Confusion Matrix - CNN-MLP Model')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        
        if save_path:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Confusion matrix saved to {save_path}")
        plt.show()
        
        return cm
    
    def plot_roc_curves(self, y_true, y_pred_proba, save_path=None):
        """Plot ROC curves for each class"""
        # Convert to one-hot
        y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=self.num_classes)
        
        plt.figure(figsize=(10, 8))
        
        for i, emotion in enumerate(self.emotions):
            fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, label=f'{emotion} (AUC = {roc_auc:.2f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', alpha=0.5)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - CNN-MLP Model')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ ROC curves saved to {save_path}")
        plt.show()
    
    def plot_class_distribution(self, y_true, y_pred, save_path=None):
        """Plot class distribution comparison"""
        unique_true, counts_true = np.unique(y_true, return_counts=True)
        unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
        
        # Ensure all classes are represented
        all_counts_true = np.zeros(len(self.emotions))
        all_counts_pred = np.zeros(len(self.emotions))
        
        for i, emotion in enumerate(self.emotions):
            if i in unique_true:
                all_counts_true[i] = counts_true[list(unique_true).index(i)]
            if i in unique_pred:
                all_counts_pred[i] = counts_pred[list(unique_pred).index(i)]
        
        x = np.arange(len(self.emotions))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar(x - width/2, all_counts_true, width, label='True Distribution', 
                       color='skyblue', edgecolor='navy', alpha=0.7)
        bars2 = ax.bar(x + width/2, all_counts_pred, width, label='Predicted Distribution', 
                       color='lightcoral', edgecolor='darkred', alpha=0.7)
        
        ax.set_xlabel('Emotion', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Class Distribution: True vs Predicted - CNN-MLP Model', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(self.emotions, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(f'{int(height)}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Class distribution saved to {save_path}")
        plt.show()
    
    def evaluate_per_class_accuracy(self, y_true, y_pred):
        """Calculate per-class accuracy"""
        class_acc = {}
        print("\n" + "="*60)
        print("📊 PER-CLASS ACCURACY")
        print("="*60)
        
        for i, emotion in enumerate(self.emotions):
            mask = y_true == i
            if np.sum(mask) > 0:
                acc = np.mean(y_pred[mask] == y_true[mask])
                class_acc[emotion] = acc
                samples = np.sum(mask)
                # Visual indicator for performance
                indicator = "✅" if acc > 0.7 else "⚠️" if acc > 0.5 else "❌"
                print(f"{indicator} {emotion:12s}: {acc:.4f} ({samples:4d} samples)")
        
        return class_acc
    
    def find_misclassifications(self, X, y_true, y_pred, num_samples=10):
        """Find and return misclassified examples"""
        misclassified_indices = np.where(y_true != y_pred)[0]
        
        if len(misclassified_indices) == 0:
            print("\n✨ No misclassifications found! Perfect model!")
            return []
        
        print(f"\n📝 Found {len(misclassified_indices)} misclassified samples")
        
        # Select random misclassifications
        selected = np.random.choice(
            misclassified_indices, 
            min(num_samples, len(misclassified_indices)),
            replace=False
        )
        
        misclassified = []
        for idx in selected:
            pred_proba = self.model.predict(X[idx:idx+1], verbose=0)[0]
            confidence = np.max(pred_proba)
            misclassified.append({
                'index': idx,
                'true': self.emotions[y_true[idx]],
                'pred': self.emotions[y_pred[idx]],
                'confidence': confidence,
                'pred_distribution': dict(zip(self.emotions, pred_proba))
            })
        
        return misclassified
    
    def run_full_evaluation(self, save_plots=True):
        """Run complete evaluation pipeline"""
        print("\n" + "="*60)
        print("🚀 STARTING MODEL EVALUATION")
        print("="*60)
        
        print("\n📂 Loading test data...")
        self.load_test_data()
        
        print("\n🤖 Making predictions...")
        y_true, y_pred, y_pred_proba = self.get_predictions()
        
        # Calculate overall accuracy
        accuracy = np.mean(y_true == y_pred)
        print(f"\n📊 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Generate classification report
        report = self.classification_report(y_true, y_pred)
        
        # Per-class accuracy
        self.evaluate_per_class_accuracy(y_true, y_pred)
        
        # Create logs directory if saving plots
        if save_plots:
            os.makedirs('logs/evaluation', exist_ok=True)
        
        # Confusion matrix
        print("\n📊 Plotting confusion matrix...")
        cm_path = 'logs/evaluation/confusion_matrix.png' if save_plots else None
        self.plot_confusion_matrix(y_true, y_pred, cm_path)
        
        # ROC curves
        print("📈 Plotting ROC curves...")
        roc_path = 'logs/evaluation/roc_curves.png' if save_plots else None
        self.plot_roc_curves(y_true, y_pred_proba, roc_path)
        
        # Class distribution
        print("📊 Plotting class distribution...")
        dist_path = 'logs/evaluation/class_distribution.png' if save_plots else None
        self.plot_class_distribution(y_true, y_pred, dist_path)
        
        # Find misclassifications
        print("\n🔍 Analyzing misclassifications...")
        misclassified = self.find_misclassifications(self.X_test, y_true, y_pred, num_samples=10)
        
        if misclassified:
            print("\n📝 Top Misclassifications:")
            print("-" * 60)
            for i, m in enumerate(misclassified[:5]):  # Show first 5
                print(f"{i+1}. True: {m['true']:12s} → Pred: {m['pred']:12s} (Conf: {m['confidence']:.4f})")
        
        # Save evaluation report
        if save_plots:
            report_path = 'logs/evaluation/evaluation_report.txt'
            with open(report_path, 'w') as f:
                f.write("EVALUATION REPORT - CNN-MLP MODEL\n")
                f.write("="*60 + "\n")
                f.write(f"Model: {self.model_path}\n")
                f.write(f"Type: {self.model_type}\n")
                f.write(f"Accuracy: {accuracy:.4f}\n")
                f.write(f"Total samples: {len(y_true)}\n")
                f.write("\nClassification Report:\n")
                for emotion in self.emotions:
                    if emotion in report:
                        f.write(f"\n{emotion}:\n")
                        f.write(f"  Precision: {report[emotion]['precision']:.4f}\n")
                        f.write(f"  Recall: {report[emotion]['recall']:.4f}\n")
                        f.write(f"  F1-Score: {report[emotion]['f1-score']:.4f}\n")
            print(f"\n✅ Evaluation report saved to {report_path}")
        
        print("\n" + "="*60)
        print("✅ EVALUATION COMPLETE")
        print("="*60)
        
        return report

def main():
    parser = argparse.ArgumentParser(description='Evaluate emotion recognition model')
    parser.add_argument('--model', type=str, default='models/saved_models/best_model.h5',
                       help='Path to trained model weights (.h5 file)')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Config file path')
    parser.add_argument('--type', type=str, default='full', choices=['full', 'lightweight'],
                       help='Model type (full or lightweight)')
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        print("   Please train a model first or check the path.")
        return
    
    evaluator = ModelEvaluator(args.model, args.config, args.type)
    evaluator.run_full_evaluation(save_plots=True)

if __name__ == "__main__":
    main()
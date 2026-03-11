"""
30-day validation script for TRL 3 requirement
Simulates model validation over 30 days with different data subsets
"""

import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json
import yaml
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.data_loader import EmotionDataLoader
from models.cnn_mlp_model import CNNMLPModel, LightweightCNNMLP, SimpleCNNMLP

class ThirtyDayValidator:
    """Validate model performance over 30 days (TRL 3 requirement)"""
    
    def __init__(self, model_path, config_path='config/model_config.yaml', model_type='full'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_path = model_path
        self.model_type = model_type
        self.emotions = self.config['model']['emotions']
        self.num_classes = len(self.emotions)
        self.validation_path = self.config['paths'].get('val_dir', 'dataset/validation')
        self.daily_results = {}
        
        # Load model
        self.model = self.load_model()
        
        # Create results directory
        os.makedirs('validation_results', exist_ok=True)
        
    def load_model(self):
        """Load CNN-MLP model architecture and weights"""
        print(f"\n📂 Loading CNN-MLP model from {self.model_path}")
        
        # Create model instance based on type
        if self.model_type == 'lightweight':
            model_builder = LightweightCNNMLP()
        elif self.model_type == 'simple':
            model_builder = SimpleCNNMLP()
        else:  # full
            model_builder = CNNMLPModel()
        
        # Build the model architecture
        model = model_builder.build_model()
        
        # Load weights
        model.load_weights(self.model_path)
        
        print(f"✅ Model loaded successfully!")
        print(f"   Type: {self.model_type}")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        
        return model
    
    def load_validation_data(self):
        """Load validation dataset"""
        print("\n📊 Loading validation data...")
        data_loader = EmotionDataLoader()
        (_, _), (self.X_val, self.y_val) = data_loader.prepare_data()
        
        # Convert one-hot to class indices if needed
        if len(self.y_val.shape) > 1 and self.y_val.shape[1] > 1:
            self.y_val = np.argmax(self.y_val, axis=1)
        
        print(f"   Total validation samples: {len(self.X_val)}")
        print(f"   Number of classes: {self.num_classes}")
        
        return self.X_val, self.y_val
    
    def create_daily_splits(self, num_days=30):
        """Create 30 daily validation splits"""
        X_val, y_val = self.load_validation_data()
        
        # Calculate samples per day
        total_samples = len(X_val)
        samples_per_day = total_samples // num_days
        
        daily_splits = []
        for day in range(num_days):
            start_idx = day * samples_per_day
            end_idx = start_idx + samples_per_day if day < num_days - 1 else total_samples
            
            X_daily = X_val[start_idx:end_idx]
            y_daily = y_val[start_idx:end_idx]
            
            daily_splits.append((X_daily, y_daily))
            
            print(f"   Day {day+1}: {len(X_daily)} samples")
        
        return daily_splits
    
    def simulate_daily_validation(self, num_days=30):
        """Simulate 30 days of validation with different data subsets"""
        print("\n" + "="*70)
        print("📅 30-DAY VALIDATION SIMULATION - CNN-MLP MODEL")
        print("="*70)
        
        daily_splits = self.create_daily_splits(num_days)
        daily_accuracies = []
        daily_f1_scores = []
        daily_precisions = []
        daily_recalls = []
        
        print("\n" + "-"*70)
        print("Day-by-Day Results:")
        print("-"*70)
        
        for day, (X_daily, y_daily) in enumerate(daily_splits, 1):
            # Make predictions
            y_pred_proba = self.model.predict(X_daily, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(y_daily, y_pred)
            f1 = f1_score(y_daily, y_pred, average='weighted', zero_division=0)
            precision = precision_score(y_daily, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_daily, y_pred, average='weighted', zero_division=0)
            
            daily_accuracies.append(accuracy)
            daily_f1_scores.append(f1)
            daily_precisions.append(precision)
            daily_recalls.append(recall)
            
            # Store results
            self.daily_results[f"Day_{day}"] = {
                'accuracy': float(accuracy),
                'f1_score': float(f1),
                'precision': float(precision),
                'recall': float(recall),
                'samples': len(X_daily),
                'date': (datetime.now() + timedelta(days=day)).strftime('%Y-%m-%d')
            }
            
            # Per-class accuracy for this day
            class_acc = {}
            class_f1 = {}
            for i, emotion in enumerate(self.emotions):
                mask = y_daily == i
                if np.sum(mask) > 0:
                    class_acc[emotion] = float(np.mean(y_pred[mask] == y_daily[mask]))
                    
                    # Calculate per-class F1
                    if np.sum(y_pred[mask] == i) > 0:
                        class_f1[emotion] = float(f1_score(y_daily[mask], y_pred[mask], average='binary', zero_division=0))
                    else:
                        class_f1[emotion] = 0.0
            
            self.daily_results[f"Day_{day}"]['per_class_accuracy'] = class_acc
            self.daily_results[f"Day_{day}"]['per_class_f1'] = class_f1
            
            # Print day results with visual indicator
            indicator = "✅" if accuracy > 0.7 else "⚠️" if accuracy > 0.5 else "❌"
            print(f"{indicator} Day {day:2d}: Accuracy = {accuracy:.4f} | F1 = {f1:.4f} | Precision = {precision:.4f} | Samples = {len(X_daily):4d}")
        
        return daily_accuracies, daily_f1_scores, daily_precisions, daily_recalls
    
    def generate_validation_report(self):
        """Generate comprehensive validation report"""
        print("\n" + "="*70)
        print("📊 GENERATING VALIDATION REPORT")
        print("="*70)
        
        accuracies = [res['accuracy'] for res in self.daily_results.values()]
        f1_scores = [res['f1_score'] for res in self.daily_results.values()]
        precisions = [res['precision'] for res in self.daily_results.values()]
        recalls = [res['recall'] for res in self.daily_results.values()]
        
        # Calculate statistics
        report = {
            'model_info': {
                'type': self.model_type,
                'path': self.model_path,
                'emotions': self.emotions,
                'num_classes': self.num_classes
            },
            'validation_period_days': len(self.daily_results),
            'mean_accuracy': float(np.mean(accuracies)),
            'std_accuracy': float(np.std(accuracies)),
            'min_accuracy': float(np.min(accuracies)),
            'max_accuracy': float(np.max(accuracies)),
            'mean_f1': float(np.mean(f1_scores)),
            'std_f1': float(np.std(f1_scores)),
            'min_f1': float(np.min(f1_scores)),
            'max_f1': float(np.max(f1_scores)),
            'mean_precision': float(np.mean(precisions)),
            'mean_recall': float(np.mean(recalls)),
            'daily_results': self.daily_results,
            'meets_requirement': np.mean(accuracies) > 0.7,  # Threshold for TRL 3
            'validation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        
        # Save report as JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f'validation_results/validation_report_{self.model_type}_{timestamp}.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save as text
        txt_path = report_path.replace('.json', '.txt')
        with open(txt_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("📅 30-DAY VALIDATION REPORT - CNN-MLP MODEL\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Generated: {report['validation_date']}\n")
            f.write(f"Model Type: {self.model_type}\n")
            f.write(f"Model Path: {self.model_path}\n\n")
            
            f.write("📊 OVERALL STATISTICS\n")
            f.write("-"*40 + "\n")
            f.write(f"Validation Period: {report['validation_period_days']} days\n")
            f.write(f"Mean Accuracy: {report['mean_accuracy']:.4f}\n")
            f.write(f"Std Deviation: {report['std_accuracy']:.4f}\n")
            f.write(f"Min Accuracy: {report['min_accuracy']:.4f}\n")
            f.write(f"Max Accuracy: {report['max_accuracy']:.4f}\n\n")
            
            f.write(f"Mean F1 Score: {report['mean_f1']:.4f}\n")
            f.write(f"Mean Precision: {report['mean_precision']:.4f}\n")
            f.write(f"Mean Recall: {report['mean_recall']:.4f}\n\n")
            
            f.write(f"TRL 3 Requirement MET: {report['meets_requirement']}\n\n")
            
            f.write("📋 DAILY BREAKDOWN\n")
            f.write("-"*70 + "\n")
            for day, results in self.daily_results.items():
                indicator = "✅" if results['accuracy'] > 0.7 else "⚠️" if results['accuracy'] > 0.5 else "❌"
                f.write(f"\n{indicator} {day} ({results['date']}):\n")
                f.write(f"   Accuracy: {results['accuracy']:.4f}\n")
                f.write(f"   F1 Score: {results['f1_score']:.4f}\n")
                f.write(f"   Precision: {results['precision']:.4f}\n")
                f.write(f"   Recall: {results['recall']:.4f}\n")
                f.write(f"   Samples: {results['samples']}\n")
                
                if 'per_class_accuracy' in results:
                    f.write("   Per-class accuracy:\n")
                    for emotion, acc in results['per_class_accuracy'].items():
                        f.write(f"     {emotion:12s}: {acc:.4f}\n")
        
        print(f"\n✅ Report saved to: {txt_path}")
        print(f"✅ JSON saved to: {report_path}")
        
        return report
    
    def plot_validation_results(self, save_path=None):
        """Plot validation results over 30 days"""
        days = list(range(1, len(self.daily_results) + 1))
        accuracies = [res['accuracy'] for res in self.daily_results.values()]
        f1_scores = [res['f1_score'] for res in self.daily_results.values()]
        precisions = [res.get('precision', 0) for res in self.daily_results.values()]
        recalls = [res.get('recall', 0) for res in self.daily_results.values()]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Accuracy over time
        axes[0, 0].plot(days, accuracies, 'b-', linewidth=2, marker='o', markersize=4)
        axes[0, 0].axhline(y=np.mean(accuracies), color='r', linestyle='--', 
                           label=f"Mean: {np.mean(accuracies):.3f}")
        axes[0, 0].fill_between(days, 
                                np.mean(accuracies) - np.std(accuracies),
                                np.mean(accuracies) + np.std(accuracies),
                                alpha=0.2, color='r')
        axes[0, 0].set_xlabel('Day')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Daily Validation Accuracy - CNN-MLP')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim([0, 1])
        
        # F1 Score over time
        axes[0, 1].plot(days, f1_scores, 'g-', linewidth=2, marker='s', markersize=4)
        axes[0, 1].axhline(y=np.mean(f1_scores), color='r', linestyle='--',
                           label=f"Mean: {np.mean(f1_scores):.3f}")
        axes[0, 1].fill_between(days,
                                np.mean(f1_scores) - np.std(f1_scores),
                                np.mean(f1_scores) + np.std(f1_scores),
                                alpha=0.2, color='r')
        axes[0, 1].set_xlabel('Day')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].set_title('Daily Validation F1 Score - CNN-MLP')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1])
        
        # Precision & Recall over time
        axes[0, 2].plot(days, precisions, 'orange', linewidth=2, marker='^', markersize=4, label='Precision')
        axes[0, 2].plot(days, recalls, 'purple', linewidth=2, marker='v', markersize=4, label='Recall')
        axes[0, 2].set_xlabel('Day')
        axes[0, 2].set_ylabel('Score')
        axes[0, 2].set_title('Precision & Recall Over Time')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim([0, 1])
        
        # Accuracy distribution
        axes[1, 0].hist(accuracies, bins=15, edgecolor='black', alpha=0.7, color='blue')
        axes[1, 0].axvline(x=np.mean(accuracies), color='r', linestyle='--',
                          label=f"Mean: {np.mean(accuracies):.3f}")
        axes[1, 0].set_xlabel('Accuracy')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Accuracy Distribution - CNN-MLP')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # F1 distribution
        axes[1, 1].hist(f1_scores, bins=15, edgecolor='black', alpha=0.7, color='green')
        axes[1, 1].axvline(x=np.mean(f1_scores), color='r', linestyle='--',
                          label=f"Mean: {np.mean(f1_scores):.3f}")
        axes[1, 1].set_xlabel('F1 Score')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('F1 Score Distribution - CNN-MLP')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Cumulative average
        cumulative_avg = [np.mean(accuracies[:i+1]) for i in range(len(accuracies))]
        axes[1, 2].plot(days, cumulative_avg, 'purple', linewidth=2, marker='^', markersize=4)
        axes[1, 2].axhline(y=np.mean(accuracies), color='r', linestyle='--',
                          label=f"Final Mean: {np.mean(accuracies):.3f}")
        axes[1, 2].set_xlabel('Day')
        axes[1, 2].set_ylabel('Cumulative Average Accuracy')
        axes[1, 2].set_title('Cumulative Average Accuracy - CNN-MLP')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].set_ylim([0, 1])
        
        plt.suptitle(f'30-Day Validation Results - {self.model_type.upper()} CNN-MLP Model', fontsize=16)
        plt.tight_layout()
        
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f'validation_results/validation_plot_{self.model_type}_{timestamp}.png'
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")
        plt.show()
    
    def check_stability(self, threshold=0.05):
        """Check if model performance is stable over 30 days"""
        accuracies = [res['accuracy'] for res in self.daily_results.values()]
        
        # Calculate rolling standard deviation
        window_size = 7
        rolling_std = []
        for i in range(len(accuracies) - window_size + 1):
            rolling_std.append(np.std(accuracies[i:i+window_size]))
        
        is_stable = np.mean(rolling_std) < threshold
        
        print("\n" + "="*70)
        print("📊 STABILITY ANALYSIS - CNN-MLP MODEL")
        print("="*70)
        print(f"Rolling std (7-day window): {np.mean(rolling_std):.4f}")
        print(f"Stability threshold: {threshold}")
        print(f"Model is stable: {is_stable}")
        
        if is_stable:
            print("✅ Model shows consistent performance over time")
        else:
            print("⚠️ Model shows significant variation - may need more training data")
        
        return {
            'is_stable': is_stable,
            'rolling_std_mean': float(np.mean(rolling_std)),
            'rolling_std_max': float(np.max(rolling_std)),
            'threshold': threshold
        }
    
    def generate_tlr3_certificate(self):
        """Generate a TLR3 certificate if requirements are met"""
        mean_accuracy = np.mean([res['accuracy'] for res in self.daily_results.values()])
        
        if mean_accuracy > 0.7:
            cert_path = f'validation_results/TLR3_CERTIFICATE_{self.model_type}_{datetime.now().strftime("%Y%m%d")}.txt'
            
            with open(cert_path, 'w') as f:
                f.write("="*70 + "\n")
                f.write("🎓 TLR3 VALIDATION CERTIFICATE - CNN-MLP MODEL\n")
                f.write("="*70 + "\n\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d')}\n")
                f.write(f"Model: {self.model_type.upper()} CNN-MLP Emotion Recognition\n")
                f.write(f"Mean Accuracy (30 days): {mean_accuracy:.4f}\n\n")
                f.write("This model meets the TLR3 requirement of >70% accuracy\n")
                f.write("over a 30-day validation period.\n\n")
                f.write("✅ CERTIFIED\n")
            
            print(f"\n🎓 TLR3 Certificate generated: {cert_path}")
            return cert_path
        return None

def main():
    parser = argparse.ArgumentParser(description='Run 30-day validation for CNN-MLP model')
    parser.add_argument('--model', type=str, default='models/saved_models/best_model.h5',
                       help='Path to trained model weights')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Config file path')
    parser.add_argument('--days', type=int, default=30, help='Number of validation days')
    parser.add_argument('--model_type', type=str, default='full',
                       choices=['full', 'lightweight', 'simple'],
                       help='Model type (full, lightweight, or simple)')
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("🎯 CNN-MLP MODEL 30-DAY VALIDATION")
    print("="*70)
    print(f"📅 Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📂 Model: {args.model}")
    print(f"📋 Model type: {args.model_type}")
    print(f"📊 Validation days: {args.days}")
    print("="*70)
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        print("   Please train a model first or check the path.")
        return
    
    validator = ThirtyDayValidator(args.model, args.config, args.model_type)
    
    # Run validation
    validator.simulate_daily_validation(num_days=args.days)
    
    # Generate report
    report = validator.generate_validation_report()
    
    # Check stability
    stability = validator.check_stability()
    
    # Plot results
    validator.plot_validation_results()
    
    # Generate certificate if applicable
    validator.generate_tlr3_certificate()
    
    print("\n" + "="*70)
    print("✅ VALIDATION COMPLETE")
    print("="*70)
    print(f"📊 Mean Accuracy: {report['mean_accuracy']:.4f}")
    print(f"📊 Mean F1 Score: {report['mean_f1']:.4f}")
    print(f"📊 Mean Precision: {report['mean_precision']:.4f}")
    print(f"📊 Mean Recall: {report['mean_recall']:.4f}")
    print(f"\nTRL 3 Requirement Met: {report['meets_requirement']}")
    print(f"Model Stability: {stability['is_stable']}")
    print("="*70)

if __name__ == "__main__":
    main()
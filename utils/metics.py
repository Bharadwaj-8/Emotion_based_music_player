"""
Evaluation metrics for emotion recognition
"""

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf

def calculate_accuracy(y_true, y_pred):
    """Calculate accuracy"""
    return np.mean(y_true == y_pred)

def calculate_precision_recall_f1(y_true, y_pred, average='weighted'):
    """Calculate precision, recall, and F1 score"""
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    precision = precision_score(y_true, y_pred, average=average)
    recall = recall_score(y_true, y_pred, average=average)
    f1 = f1_score(y_true, y_pred, average=average)
    
    return precision, recall, f1

def calculate_confusion_matrix(y_true, y_pred, labels=None):
    """Calculate confusion matrix"""
    return confusion_matrix(y_true, y_pred, labels=labels)

def calculate_per_class_accuracy(y_true, y_pred, num_classes):
    """Calculate accuracy for each class"""
    class_acc = []
    for i in range(num_classes):
        mask = y_true == i
        if np.sum(mask) > 0:
            acc = np.mean(y_pred[mask] == y_true[mask])
            class_acc.append(acc)
        else:
            class_acc.append(0.0)
    return class_acc

def calculate_roc_auc(y_true, y_pred_proba, num_classes):
    """Calculate ROC AUC for each class"""
    from sklearn.preprocessing import label_binarize
    
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    
    # Calculate ROC curve and AUC for each class
    fpr = {}
    tpr = {}
    roc_auc = {}
    
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    return fpr, tpr, roc_auc

class MetricsTracker:
    """Track metrics during training and evaluation"""
    
    def __init__(self):
        self.history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
    def update(self, logs):
        """Update metrics from training logs"""
        for key in self.history:
            if key in logs:
                self.history[key].append(logs[key])
    
    def get_best_epoch(self, metric='val_accuracy', mode='max'):
        """Get best epoch based on metric"""
        values = self.history.get(metric, [])
        if not values:
            return None
        
        if mode == 'max':
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)
        
        return best_idx, values[best_idx]
    
    def plot_history(self, save_path=None):
        """Plot training history"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        if 'accuracy' in self.history and 'val_accuracy' in self.history:
            axes[0].plot(self.history['accuracy'], label='Train')
            axes[0].plot(self.history['val_accuracy'], label='Validation')
            axes[0].set_title('Model Accuracy')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Accuracy')
            axes[0].legend()
            axes[0].grid(True)
        
        # Plot loss
        if 'loss' in self.history and 'val_loss' in self.history:
            axes[1].plot(self.history['loss'], label='Train')
            axes[1].plot(self.history['val_loss'], label='Validation')
            axes[1].set_title('Model Loss')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Loss')
            axes[1].legend()
            axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()

class ConfusionMatrixCallback(tf.keras.callbacks.Callback):
    """Callback to compute confusion matrix after each epoch"""
    
    def __init__(self, validation_data, class_names):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names
        self.confusion_matrices = []
        
    def on_epoch_end(self, epoch, logs=None):
        X_val, y_val = self.validation_data
        y_pred = self.model.predict(X_val)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_val, axis=1)
        
        cm = confusion_matrix(y_true, y_pred_classes)
        self.confusion_matrices.append(cm)
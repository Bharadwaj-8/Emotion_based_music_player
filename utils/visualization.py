"""
Visualization utilities for emotion recognition
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import cv2

def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', 
                         normalize=False, save_path=None):
    """Plot confusion matrix"""
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
               xticklabels=class_names,
               yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_training_history(history, save_path=None):
    """Plot training history from Keras history object"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_class_distribution(y, class_names, title='Class Distribution', save_path=None):
    """Plot class distribution"""
    unique, counts = np.unique(y, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(class_names, counts, color='skyblue')
    plt.title(title)
    plt.xlabel('Class')
    plt.ylabel('Count')
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_sample_predictions(X, y_true, y_pred, class_names, num_samples=16, save_path=None):
    """Plot sample images with true and predicted labels"""
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    fig, axes = plt.subplots(4, 4, figsize=(15, 15))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        # Get image
        img = X[idx].squeeze() if len(X[idx].shape) == 3 else X[idx]
        
        # Get labels
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        
        # Determine color based on correct/incorrect
        color = 'green' if y_true[idx] == y_pred[idx] else 'red'
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}', color=color)
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_roc_curves(fpr, tpr, roc_auc, class_names, save_path=None):
    """Plot ROC curves for each class"""
    plt.figure(figsize=(10, 8))
    
    for i, class_name in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], label=f'{class_name} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_model_architecture(model, save_path=None):
    """Plot model architecture"""
    from tensorflow.keras.utils import plot_model
    
    plot_model(model, to_file=save_path, show_shapes=True, show_layer_names=True)
    print(f"Model architecture saved to {save_path}")

def create_emotion_color_map(emotions):
    """Create color map for emotions"""
    colors = plt.cm.tab10(np.linspace(0, 1, len(emotions)))
    return {emotion: colors[i] for i, emotion in enumerate(emotions)}

def plot_emotion_timeline(emotion_history, emotions, save_path=None):
    """Plot emotion timeline from real-time detection"""
    if not emotion_history:
        return
    
    timestamps = [h['timestamp'] for h in emotion_history]
    emotion_indices = [emotions.index(h['emotion']) for h in emotion_history if h['emotion']]
    
    plt.figure(figsize=(15, 5))
    plt.scatter(timestamps, emotion_indices, c=emotion_indices, cmap='tab10', alpha=0.6)
    plt.yticks(range(len(emotions)), emotions)
    plt.xlabel('Time')
    plt.ylabel('Emotion')
    plt.title('Emotion Timeline')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path)
    plt.show()
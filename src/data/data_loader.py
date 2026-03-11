"""
Data loader for emotion recognition dataset
Handles loading images from directory structure and preparing for training
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import yaml
from tqdm import tqdm
import random

class EmotionDataLoader:
    """Load and prepare emotion dataset for training"""
    
    def __init__(self, config_path='config/model_config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.train_dir = self.config['paths']['train_dir']
        self.val_dir = self.config['paths']['val_dir']
        self.emotions = self.config['model']['emotions']
        self.img_size = tuple(self.config['model']['input_size'][:2])
        self.num_classes = len(self.emotions)
        
        self.emotion_to_idx = {emotion: idx for idx, emotion in enumerate(self.emotions)}
        self.idx_to_emotion = {idx: emotion for idx, emotion in enumerate(self.emotions)}
        
    def load_data_from_directory(self, data_dir, max_samples_per_class=None):
        """
        Load images and labels from directory structure
        
        Args:
            data_dir: Directory containing emotion subfolders
            max_samples_per_class: Maximum samples to load per class (for balanced loading)
        
        Returns:
            images: numpy array of images
            labels: numpy array of labels
        """
        images = []
        labels = []
        class_counts = {}
        
        # Initialize class counts
        for emotion in self.emotions:
            class_counts[emotion] = 0
        
        # Walk through directory
        for emotion in self.emotions:
            emotion_dir = os.path.join(data_dir, emotion)
            if not os.path.exists(emotion_dir):
                print(f"Warning: {emotion_dir} not found. Skipping...")
                continue
            
            # Get all image files
            image_files = [f for f in os.listdir(emotion_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # Limit samples if specified
            if max_samples_per_class:
                image_files = random.sample(image_files, min(len(image_files), max_samples_per_class))
            
            print(f"Loading {len(image_files)} images from {emotion}...")
            
            for img_file in tqdm(image_files, desc=f"Loading {emotion}"):
                img_path = os.path.join(emotion_dir, img_file)
                try:
                    # Read image in grayscale
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        # Resize to target size
                        img = cv2.resize(img, self.img_size)
                        
                        # Normalize
                        img = img.astype('float32') / 255.0
                        
                        images.append(img)
                        labels.append(self.emotion_to_idx[emotion])
                        class_counts[emotion] += 1
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        print("\nClass distribution:")
        for emotion, count in class_counts.items():
            print(f"  {emotion}: {count} images")
        
        return np.array(images), np.array(labels)
    
    def prepare_data(self, validation_split=0.2, augment_training=True):
        """
        Prepare training and validation data
        
        Args:
            validation_split: Fraction of training data to use for validation
            augment_training: Whether to apply augmentation to training data
        
        Returns:
            train_data, val_data: Tuples of (X, y) for training and validation
        """
        print("Loading training data...")
        X_train, y_train = self.load_data_from_directory(self.train_dir)
        
        print("\nLoading validation data...")
        X_val, y_val = self.load_data_from_directory(self.val_dir)
        
        # If no validation directory, split from training
        if len(X_val) == 0 and validation_split > 0:
            print(f"No validation directory found. Splitting {validation_split*100}% from training...")
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, 
                test_size=validation_split, 
                stratify=y_train,
                random_state=42
            )
        
        # Add channel dimension
        X_train = X_train.reshape(-1, self.img_size[0], self.img_size[1], 1)
        X_val = X_val.reshape(-1, self.img_size[0], self.img_size[1], 1)
        
        # Convert labels to categorical
        y_train = to_categorical(y_train, num_classes=self.num_classes)
        y_val = to_categorical(y_val, num_classes=self.num_classes)
        
        print(f"\nFinal dataset shapes:")
        print(f"  Training: {X_train.shape}, Labels: {y_train.shape}")
        print(f"  Validation: {X_val.shape}, Labels: {y_val.shape}")
        
        return (X_train, y_train), (X_val, y_val)
    
    def create_tf_dataset(self, X, y, batch_size=32, augment=False, shuffle=True):
        """
        Create TensorFlow dataset with optional augmentation
        
        Args:
            X: Image data
            y: Labels
            batch_size: Batch size
            augment: Whether to apply augmentation
            shuffle: Whether to shuffle dataset
        
        Returns:
            tf.data.Dataset
        """
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(X))
        
        if augment:
            dataset = dataset.map(
                self.augment_image, 
                num_parallel_calls=tf.data.AUTOTUNE
            )
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def augment_image(self, image, label):
        """
        Data augmentation for training images
        
        Args:
            image: Input image
            label: Corresponding label
        
        Returns:
            Augmented image and label
        """
        # Random brightness adjustment
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_brightness(image, max_delta=0.2)
        
        # Random contrast adjustment
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
        
        # Random horizontal flip
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_flip_left_right(image)
        
        # Random rotation (small angle)
        if tf.random.uniform(()) > 0.5:
            image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        
        # Add small amount of noise
        if tf.random.uniform(()) > 0.5:
            noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.05)
            image = tf.clip_by_value(image + noise, 0.0, 1.0)
        
        return image, label
    
    def get_class_weights(self, y_train):
        """
        Calculate class weights for imbalanced datasets
        
        Args:
            y_train: Training labels (one-hot encoded)
        
        Returns:
            Dictionary of class weights
        """
        class_counts = np.sum(y_train, axis=0)
        total_samples = np.sum(class_counts)
        
        class_weights = {}
        for i in range(self.num_classes):
            class_weights[i] = total_samples / (self.num_classes * class_counts[i])
        
        return class_weights
    
    def visualize_samples(self, X, y, num_samples=16, save_path=None):
        """
        Visualize sample images from dataset
        
        Args:
            X: Image data
            y: Labels
            num_samples: Number of samples to visualize
            save_path: Path to save visualization
        """
        import matplotlib.pyplot as plt
        
        indices = np.random.choice(len(X), num_samples, replace=False)
        
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()
        
        for i, idx in enumerate(indices):
            axes[i].imshow(X[idx].squeeze(), cmap='gray')
            emotion_idx = np.argmax(y[idx])
            axes[i].set_title(self.idx_to_emotion[emotion_idx])
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()
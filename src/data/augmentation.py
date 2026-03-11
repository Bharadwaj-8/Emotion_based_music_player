"""
Advanced data augmentation techniques
"""

import numpy as np
import cv2
import tensorflow as tf
import albumentations as A

class AdvancedAugmentation:
    """Advanced augmentation pipeline using albumentations"""
    
    def __init__(self, config_path='config/model_config.yaml'):
        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        aug_config = self.config['augmentation']
        
        self.train_transform = A.Compose([
            A.RandomRotate90(p=0.5),
            A.Flip(p=0.5),
            A.Transpose(p=0.5),
            A.OneOf([
                A.MotionBlur(p=0.2),
                A.MedianBlur(blur_limit=3, p=0.1),
                A.Blur(blur_limit=3, p=0.1),
            ], p=0.3),
            A.OneOf([
                A.OpticalDistortion(p=0.3),
                A.GridDistortion(p=0.1),
                A.PiecewiseAffine(p=0.3),
            ], p=0.3),
            A.OneOf([
                A.CLAHE(clip_limit=2),
                A.Sharpen(),
                A.Emboss(),
                A.RandomBrightnessContrast(),
            ], p=0.3),
            A.HueSaturationValue(p=0.3),
        ])
        
        self.val_transform = A.Compose([
            # Only minimal preprocessing for validation
        ])
    
    def apply_train_augmentation(self, image):
        """Apply training augmentation to single image"""
        augmented = self.train_transform(image=image)
        return augmented['image']
    
    def apply_val_augmentation(self, image):
        """Apply validation augmentation to single image"""
        augmented = self.val_transform(image=image)
        return augmented['image']
    
    def apply_batch_augmentation(self, images, is_training=True):
        """Apply augmentation to batch of images"""
        transform = self.train_transform if is_training else self.val_transform
        augmented = []
        
        for img in images:
            aug_img = transform(image=img)['image']
            augmented.append(aug_img)
        
        return np.array(augmented)

class TFDataAugmentation:
    """TensorFlow-based data augmentation"""
    
    def __init__(self):
        pass
    
    @tf.function
    def augment(self, image, label):
        """Apply augmentation using TensorFlow ops"""
        # Random brightness
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_brightness(image, max_delta=0.2)
        
        # Random contrast
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
        
        # Random saturation (if RGB)
        if image.shape[-1] == 3:
            if tf.random.uniform(()) > 0.5:
                image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
        
        # Random hue (if RGB)
        if image.shape[-1] == 3:
            if tf.random.uniform(()) > 0.5:
                image = tf.image.random_hue(image, max_delta=0.1)
        
        # Random flip
        if tf.random.uniform(()) > 0.5:
            image = tf.image.random_flip_left_right(image)
        
        # Random rotation (90-degree increments)
        if tf.random.uniform(()) > 0.5:
            k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
            image = tf.image.rot90(image, k=k)
        
        # Add noise
        if tf.random.uniform(()) > 0.7:
            noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.05)
            image = tf.clip_by_value(image + noise, 0.0, 1.0)
        
        return image, label
    
    def get_augmentation_layer(self):
        """Get Keras preprocessing layer"""
        return tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.2),
        ])

class MixupAugmentation:
    """Mixup augmentation technique"""
    
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def mixup(self, x1, y1, x2, y2):
        """Apply mixup between two samples"""
        lam = np.random.beta(self.alpha, self.alpha)
        
        x = lam * x1 + (1 - lam) * x2
        y = lam * y1 + (1 - lam) * y2
        
        return x, y
    
    def mixup_batch(self, X, y):
        """Apply mixup to entire batch"""
        batch_size = len(X)
        indices = np.random.permutation(batch_size)
        
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        lam = np.random.beta(self.alpha, self.alpha, size=(batch_size, 1, 1, 1))
        
        X_mixed = lam * X + (1 - lam) * X_shuffled
        y_mixed = lam.reshape(batch_size, 1) * y + (1 - lam.reshape(batch_size, 1)) * y_shuffled
        
        return X_mixed, y_mixed

class CutoutAugmentation:
    """Cutout augmentation - randomly mask out square regions"""
    
    def __init__(self, mask_size=8, probability=0.5):
        self.mask_size = mask_size
        self.probability = probability
    
    def apply_cutout(self, image):
        """Apply cutout to single image"""
        if np.random.random() > self.probability:
            return image
        
        h, w = image.shape[:2]
        
        # Random center
        cx = np.random.randint(0, w)
        cy = np.random.randint(0, h)
        
        # Calculate mask boundaries
        x1 = np.clip(cx - self.mask_size // 2, 0, w)
        x2 = np.clip(cx + self.mask_size // 2, 0, w)
        y1 = np.clip(cy - self.mask_size // 2, 0, h)
        y2 = np.clip(cy + self.mask_size // 2, 0, h)
        
        # Apply mask
        image[y1:y2, x1:x2] = 0
        
        return image
    
    def apply_batch_cutout(self, images):
        """Apply cutout to batch of images"""
        result = []
        for img in images:
            result.append(self.apply_cutout(img))
        return np.array(result)
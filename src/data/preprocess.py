"""
Preprocessing utilities for emotion recognition
"""

import cv2
import numpy as np
import tensorflow as tf

class FacePreprocessor:
    """Preprocess face images for emotion recognition"""
    
    def __init__(self, target_size=(48, 48), normalize=True):
        self.target_size = target_size
        self.normalize = normalize
        
    def preprocess(self, image):
        """
        Preprocess single image
        
        Args:
            image: Input image (can be RGB or grayscale)
        
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Resize
        image = cv2.resize(image, self.target_size)
        
        # Normalize
        if self.normalize:
            image = image.astype('float32') / 255.0
        
        # Add channel dimension
        image = image.reshape(self.target_size[0], self.target_size[1], 1)
        
        return image
    
    def preprocess_batch(self, images):
        """
        Preprocess batch of images
        
        Args:
            images: List or array of images
        
        Returns:
            Batch of preprocessed images
        """
        processed = []
        for img in images:
            processed.append(self.preprocess(img))
        
        return np.array(processed)
    
    def enhance_contrast(self, image):
        """
        Apply CLAHE for contrast enhancement
        
        Args:
            image: Grayscale image
        
        Returns:
            Contrast-enhanced image
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(image)
    
    def detect_and_crop_face(self, image, face_cascade):
        """
        Detect and crop face from image
        
        Args:
            image: Input image
            face_cascade: Haar cascade for face detection
        
        Returns:
            Cropped face image or None if no face detected
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None
        
        # Take the largest face
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        
        # Crop face with margin
        margin = int(0.1 * w)
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(gray.shape[1] - x, w + 2*margin)
        h = min(gray.shape[0] - y, h + 2*margin)
        
        face = gray[y:y+h, x:x+w]
        
        return face
    
    def standardize_illumination(self, image):
        """
        Standardize illumination using histogram equalization
        
        Args:
            image: Grayscale image
        
        Returns:
            Illumination-normalized image
        """
        return cv2.equalizeHist(image)
    
    def remove_noise(self, image, method='gaussian'):
        """
        Remove noise from image
        
        Args:
            image: Input image
            method: 'gaussian' or 'median'
        
        Returns:
            Denoised image
        """
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (3, 3), 0)
        elif method == 'median':
            return cv2.medianBlur(image, 3)
        else:
            return image

class DataAugmentation:
    """Data augmentation techniques for training"""
    
    def __init__(self):
        pass
    
    def random_rotation(self, image, angle_range=20):
        """Random rotation within angle range"""
        angle = np.random.uniform(-angle_range, angle_range)
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        return cv2.warpAffine(image, M, (w, h))
    
    def random_shift(self, image, shift_range=0.1):
        """Random translation"""
        h, w = image.shape[:2]
        tx = np.random.uniform(-shift_range * w, shift_range * w)
        ty = np.random.uniform(-shift_range * h, shift_range * h)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(image, M, (w, h))
    
    def random_flip(self, image):
        """Random horizontal flip"""
        if np.random.random() > 0.5:
            return cv2.flip(image, 1)
        return image
    
    def random_brightness(self, image, delta=0.2):
        """Random brightness adjustment"""
        value = np.random.uniform(-delta, delta)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) if len(image.shape) == 3 else image
        hsv = hsv.astype(np.float32)
        hsv[:, :, 2] *= (1 + value)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) if len(image.shape) == 3 else hsv[:, :, 2]
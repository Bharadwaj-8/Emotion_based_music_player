"""
Real-time emotion prediction from face images
"""

import numpy as np
import tensorflow as tf
import time
import sys
import os
from collections import deque

class EmotionPredictor:
    """Real-time emotion prediction from face images"""
    
    def __init__(self, model=None, model_path='models/saved_models/best_model.h5', 
                 model_type='full',
                 emotions=None,
                 smoothing_window=5):
        """
        Initialize emotion predictor
        
        Args:
            model: Pre-loaded TensorFlow model (optional)
            model_path: Path to trained model weights (used only if model is None)
            model_type: Type of model ('full', 'lightweight', 'simple')
            emotions: List of emotion labels
            smoothing_window: Number of predictions to average for smoothing
        """
        self.model_path = model_path
        self.model_type = model_type
        
        # Load emotions from config if not provided
        if emotions is None:
            import yaml
            config_path = 'config/model_config.yaml'
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                self.emotions = config['model']['emotions']
            else:
                # Default emotions if config not found
                self.emotions = ['happy', 'sad', 'angry']
        else:
            self.emotions = emotions
        
        self.num_classes = len(self.emotions)
        
        # Use provided model or load from path
        if model is not None:
            self.model = model
            print("✅ Using pre-loaded model")
        else:
            self.model = self._load_model()
        
        # For prediction smoothing
        self.smoothing_window = smoothing_window
        self.prediction_history = deque(maxlen=smoothing_window)
        self.confidence_history = deque(maxlen=smoothing_window)
        
        # For performance tracking
        self.inference_times = []
        
        # Color mapping for emotions
        self.color_map = {
            'happy': (0, 255, 0),    # Green
            'sad': (255, 0, 0),       # Blue
            'angry': (0, 0, 255)       # Red
        }
        
        # Emoji mapping for emotions
        self.emoji_map = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠'
        }
        
        # Warm up the model
        if self.model is not None:
            self.warmup()
        
    def _load_model(self):
        """Load model based on model_type (only called if model not provided)"""
        print(f"Loading {self.model_type} model from {self.model_path}...")
        
        # Add project root to path for imports
        sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        
        try:
            if self.model_type == 'lightweight':
                from models.hybrid_cnn_transformer import LightweightCNNMLP
                model_builder = LightweightCNNMLP()
            elif self.model_type == 'simple':
                from models.hybrid_cnn_transformer import SimpleCNNMLP
                model_builder = SimpleCNNMLP()
            else:  # full
                from models.hybrid_cnn_transformer import CNNMLPModel
                model_builder = CNNMLPModel()
            
            # Build model architecture
            print(f"Building {self.model_type} model architecture...")
            model_builder.build_model()
            
            # Load weights
            print(f"Loading weights from {self.model_path}...")
            model_builder.model.load_weights(self.model_path)
            
            print(f"✅ {self.model_type} model loaded successfully!")
            return model_builder.model
            
        except Exception as e:
            print(f"⚠️ Could not load as CNN-MLP model: {e}")
            print("Falling back to direct model loading...")
            
            # Fallback to direct loading
            try:
                model = tf.keras.models.load_model(self.model_path)
                print("✅ Model loaded directly with keras")
                return model
            except Exception as e2:
                print(f"❌ Could not load model: {e2}")
                return None
    
    def predict(self, face_input):
        """
        Predict emotion from preprocessed face input
        
        Args:
            face_input: Preprocessed face image
            
        Returns:
            emotion: Predicted emotion label
            confidence: Confidence score
            all_probs: All emotion probabilities
        """
        if self.model is None:
            return self.emotions[1], 0.5, np.ones(len(self.emotions)) / len(self.emotions)
        
        try:
            start_time = time.time()
            
            # Make prediction
            predictions = self.model.predict(face_input, verbose=0)[0]
            
            # Get emotion with highest probability
            emotion_idx = np.argmax(predictions)
            emotion = self.emotions[emotion_idx]
            confidence = predictions[emotion_idx]
            
            # Update history for smoothing
            self.prediction_history.append(emotion_idx)
            self.confidence_history.append(confidence)
            
            # Track inference time
            inference_time = time.time() - start_time
            self.inference_times.append(inference_time)
            
            return emotion, confidence, predictions
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return self.emotions[1], 0.5, np.ones(len(self.emotions)) / len(self.emotions)
    
    def predict_smooth(self, face_input):
        """
        Predict emotion with temporal smoothing
        
        Args:
            face_input: Preprocessed face image
            
        Returns:
            emotion: Smoothed emotion label
            confidence: Smoothed confidence
            all_probs: Raw probabilities
        """
        # Get raw prediction
        emotion, confidence, probs = self.predict(face_input)
        
        # Apply temporal smoothing
        if len(self.prediction_history) >= self.smoothing_window:
            # Get most common emotion in history
            from collections import Counter
            counter = Counter(self.prediction_history)
            smoothed_idx = counter.most_common(1)[0][0]
            smoothed_emotion = self.emotions[smoothed_idx]
            
            # Average confidence
            smoothed_confidence = np.mean(list(self.confidence_history))
            
            return smoothed_emotion, smoothed_confidence, probs
        
        return emotion, confidence, probs
    
    def get_emotion_color(self, emotion):
        """Get color code for emotion (for visualization)"""
        return self.color_map.get(emotion, (255, 255, 255))
    
    def get_emotion_emoji(self, emotion):
        """Get emoji for emotion"""
        return self.emoji_map.get(emotion, '😐')
    
    def warmup(self, num_iterations=5):
        """Warm up the model for better first prediction performance"""
        if self.model is None:
            return
        
        # Create dummy input matching model's expected shape
        input_shape = self.model.input_shape
        dummy_input = np.zeros((1, input_shape[1], input_shape[2], input_shape[3]), dtype=np.float32)
        
        for i in range(num_iterations):
            self.model.predict(dummy_input, verbose=0)
        print(f"✅ Model warmed up with {num_iterations} dummy predictions")
    
    def reset_history(self):
        """Reset prediction history"""
        self.prediction_history.clear()
        self.confidence_history.clear()
        print("Prediction history reset")
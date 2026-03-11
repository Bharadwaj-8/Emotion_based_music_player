import tensorflow as tf
from tensorflow.keras import layers, Model
import yaml
import numpy as np


class CNNMLPModel:
    """Hybrid CNN-MLP model for emotion recognition"""
    
    def __init__(self, config_path='config/model_config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.input_shape = tuple(self.config['model']['input_size'])
        self.num_classes = self.config['model']['num_classes']
    
    def build_cnn_frontend(self, inputs):
        """Build CNN frontend for local feature extraction"""
        x = inputs
        
        # First convolutional block (32 filters)
        x = layers.Conv2D(32, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(32, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Second convolutional block (64 filters)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Third convolutional block (128 filters)
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Fourth convolutional block (256 filters) for richer features
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        return x
    
    def build_mlp_classifier(self, cnn_features):
        """Build MLP classifier (replaces transformer)"""
        x = cnn_features
        
        # Flatten or Global Pooling to convert 2D features to 1D
        x = layers.GlobalAveragePooling2D()(x)
        
        # MLP layers for classification
        # Each MLP layer learns increasingly abstract combinations of CNN features
        
        # Layer 1: High-capacity layer to capture complex patterns
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        # Layer 2: Medium capacity for feature refinement
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        # Layer 3: Lower capacity for final feature combination
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        return outputs
    
    def build_model(self):
        """Build complete hybrid CNN-MLP model"""
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # CNN frontend for local feature extraction
        cnn_features = self.build_cnn_frontend(inputs)
        
        # MLP classifier (replaces transformer)
        outputs = self.build_mlp_classifier(cnn_features)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model with optimizer and loss"""
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        
        return self.model
    
    def get_model_summary(self):
        """Print model summary"""
        if self.model:
            return self.model.summary()
        else:
            return "Model not built yet"


# Lightweight version for faster training and inference
class LightweightCNNMLP(CNNMLPModel):
    """Optimized version for faster training and inference"""
    
    def build_cnn_frontend(self, inputs):
        """Lighter CNN frontend with fewer filters"""
        x = inputs
        
        # First convolutional block (16 filters)
        x = layers.Conv2D(16, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(16, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.2)(x)
        
        # Second convolutional block (32 filters)
        x = layers.Conv2D(32, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(32, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.2)(x)
        
        # Third convolutional block (64 filters)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.2)(x)
        
        return x
    
    def build_mlp_classifier(self, cnn_features):
        """Lighter MLP classifier"""
        x = cnn_features
        
        # Global pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Simpler MLP with fewer neurons
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        return outputs


# Even simpler version for very fast training
class SimpleCNNMLP(CNNMLPModel):
    """Simplest CNN + MLP for quick prototyping"""
    
    def build_cnn_frontend(self, inputs):
        """Minimal CNN"""
        x = inputs
        
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        return x
    
    def build_mlp_classifier(self, cnn_features):
        """Minimal MLP"""
        x = cnn_features
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        return outputs
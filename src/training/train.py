"""
Training script for emotion recognition model
"""

import os
import sys
import yaml
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from datetime import datetime
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Import CNN-MLP models instead of transformer models
from models.cnn_mlp_model import CNNMLPModel, LightweightCNNMLP, SimpleCNNMLP
from src.data.data_loader import EmotionDataLoader
from models.model_utils import create_checkpoint_callback, save_model_info, get_cnn_mlp_model_summary

class EmotionTrainer:
    """Train the emotion recognition model using CNN-MLP architecture"""
    
    def __init__(self, config_path='config/model_config.yaml', model_type='full'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_type = model_type
        self.model = None
        self.history = None
        
        # Initialize data loader
        self.data_loader = EmotionDataLoader(config_path)
        
        # Create checkpoint directory
        checkpoint_dir = self.config['paths'].get('checkpoint_dir', 'models/checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Create saved models directory
        saved_models_dir = os.path.dirname(self.config['paths'].get('model_save_path', 'models/saved_models/best_model.h5'))
        os.makedirs(saved_models_dir, exist_ok=True)
        
        print(f"✅ Checkpoint directory: {checkpoint_dir}")
        print(f"✅ Model save directory: {saved_models_dir}")
        
    def prepare_data(self):
        """Load and prepare datasets"""
        print("\n" + "=" * 60)
        print("📊 PREPARING DATA")
        print("=" * 60)
        
        (self.X_train, self.y_train), (self.X_val, self.y_val) = self.data_loader.prepare_data(
            validation_split=self.config['training'].get('validation_split', 0.2)
        )
        
        # Create tf datasets
        batch_size = self.config['training']['batch_size']
        
        self.train_dataset = self.data_loader.create_tf_dataset(
            self.X_train, self.y_train, 
            batch_size=batch_size, 
            augment=True,
            shuffle=True
        )
        
        self.val_dataset = self.data_loader.create_tf_dataset(
            self.X_val, self.y_val, 
            batch_size=batch_size, 
            augment=False,
            shuffle=False
        )
        
        # Calculate class weights for imbalanced data
        self.class_weights = self.data_loader.get_class_weights(self.y_train)
        
        print(f"\n📈 Training samples: {len(self.X_train)}")
        print(f"📊 Validation samples: {len(self.X_val)}")
        print(f"🔄 Batch size: {batch_size}")
        print(f"⚖️  Class weights: {self.class_weights}")
        
        print("\n✅ Data preparation complete!")
        
    def build_model(self):
        """Build and compile the CNN-MLP model"""
        print("\n" + "=" * 60)
        print("🏗️  BUILDING CNN-MLP MODEL")
        print("=" * 60)
        
        # Initialize model based on type
        if self.model_type == 'lightweight':
            print("📦 Using Lightweight CNN-MLP model")
            self.model_builder = LightweightCNNMLP()
        elif self.model_type == 'simple':
            print("📦 Using Simple CNN-MLP model (fastest)")
            self.model_builder = SimpleCNNMLP()
        else:  # full
            print("📦 Using Full CNN-MLP model")
            self.model_builder = CNNMLPModel()
        
        # Build the model
        self.model = self.model_builder.build_model()
        
        # Compile the model
        self.model = self.model_builder.compile_model(
            learning_rate=self.config['training']['learning_rate']
        )
        
        # Print model summary
        print("\n" + "=" * 60)
        print("📋 MODEL ARCHITECTURE")
        print("=" * 60)
        self.model.summary()
        
        # Get CNN-MLP specific summary
        cnn_mlp_summary = get_cnn_mlp_model_summary(self.model)
        print("\n" + "=" * 60)
        print("📊 CNN-MLP MODEL STATS")
        print("=" * 60)
        print(f"Total layers: {cnn_mlp_summary['total_layers']}")
        print(f"  • CNN layers: {cnn_mlp_summary['cnn_layers']}")
        print(f"  • MLP layers: {cnn_mlp_summary['mlp_layers']}")
        print(f"  • Pooling layers: {cnn_mlp_summary['pooling_layers']}")
        print(f"  • Dropout layers: {cnn_mlp_summary['dropout_layers']}")
        print(f"  • Batch Norm layers: {cnn_mlp_summary['batch_norm_layers']}")
        
        print("\n✅ Model built successfully!")
        
    def get_callbacks(self):
        """Get training callbacks"""
        callbacks = []
        
        # Get paths from config
        model_save_path = self.config['paths'].get('model_save_path', 'models/saved_models/best_model.h5')
        checkpoint_dir = self.config['paths'].get('checkpoint_dir', 'models/checkpoints')
        
        # Model checkpoint to save best model
        checkpoint = ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            save_weights_only=False,  # Save entire model
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Additional checkpoint for each epoch
        # Additional checkpoint for each epoch
        epoch_checkpoint = ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 
                         'epoch-{epoch:02d}-val_acc-{val_accuracy:.4f}.weights.h5'),  # ✅ Changed extension
            monitor='val_accuracy',
            save_best_only=False,
            save_weights_only=True,
            verbose=0
        )
        callbacks.append(epoch_checkpoint)
        
        # Early stopping to prevent overfitting
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.config['training'].get('early_stopping_patience', 10),
            restore_best_weights=True,
            verbose=1,
            mode='min'
        )
        callbacks.append(early_stopping)
        
        # Reduce learning rate when plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=self.config['training'].get('reduce_lr_patience', 5),
            min_lr=1e-7,
            verbose=1,
            mode='min'
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard for visualization
        log_dir = os.path.join('logs', 'fit', datetime.now().strftime('%Y%m%d-%H%M%S'))
        tensorboard = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch',
            profile_batch=0
        )
        callbacks.append(tensorboard)
        
        # CSV logger
        csv_logger = tf.keras.callbacks.CSVLogger(
            os.path.join('logs', f'training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'),
            separator=',',
            append=False
        )
        callbacks.append(csv_logger)
        
        # Learning rate scheduler (optional backup)
        lr_scheduler = tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: self.config['training']['learning_rate'] * (0.9 ** epoch),
            verbose=0
        )
        callbacks.append(lr_scheduler)
        
        return callbacks
    
    def train(self):
        """Train the CNN-MLP model"""
        if self.model is None:
            self.build_model()
        
        print("\n" + "=" * 60)
        print("🎯 STARTING TRAINING")
        print("=" * 60)
        print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📊 Model type: {self.model_type.upper()}")
        print(f"📈 Epochs: {self.config['training']['epochs']}")
        print(f"🔄 Batch size: {self.config['training']['batch_size']}")
        print(f"📉 Learning rate: {self.config['training']['learning_rate']}")
        print(f"⚖️  Optimizer: Adam")
        print(f"📋 Loss: Categorical Crossentropy")
        print("=" * 60)
        
        callbacks = self.get_callbacks()
        
        # Train the model
        self.history = self.model.fit(
            self.train_dataset,
            validation_data=self.val_dataset,
            epochs=self.config['training']['epochs'],
            callbacks=callbacks,
            class_weight=self.class_weights,
            verbose=1
        )
        
        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETE")
        print("=" * 60)
        
        # Show best metrics
        best_epoch = np.argmin(self.history.history['val_loss'])
        print(f"\n🏆 Best Model (Epoch {best_epoch + 1}):")
        print(f"  Validation Accuracy: {self.history.history['val_accuracy'][best_epoch]:.4f}")
        print(f"  Validation Loss: {self.history.history['val_loss'][best_epoch]:.4f}")
        
        return self.history
    
    def evaluate(self):
        """Evaluate the model on validation data"""
        print("\n" + "=" * 60)
        print("📊 EVALUATING MODEL")
        print("=" * 60)
        
        if self.model is None:
            # Load best model
            model_path = self.config['paths'].get('model_save_path', 'models/saved_models/best_model.h5')
            print(f"📂 Loading best model from {model_path}")
            
            # For CNN-MLP, we need to load weights into the model architecture
            model_type = self.model_type
            if model_type == 'lightweight':
                model_builder = LightweightCNNMLP()
            elif model_type == 'simple':
                model_builder = SimpleCNNMLP()
            else:
                model_builder = CNNMLPModel()
            
            self.model = model_builder.build_model()
            self.model.load_weights(model_path)
            print("✅ Model loaded successfully!")
        
        # Evaluate
        print("\n🔍 Running evaluation...")
        results = self.model.evaluate(self.val_dataset, verbose=1)
        
        # Map metrics
        metric_names = ['loss', 'accuracy']
        if len(results) >= 4:  # If precision and recall are included
            metric_names.extend(['precision', 'recall'])
        
        print("\n📈 Validation Results:")
        print("-" * 40)
        for i, name in enumerate(metric_names):
            if i < len(results):
                print(f"  {name:12s}: {results[i]:.4f}")
        
        # Calculate F1 score if precision and recall available
        if len(results) >= 4:
            precision = results[2]
            recall = results[3]
            f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
            print(f"  f1_score    : {f1:.4f}")
        
        print("-" * 40)
        
        return dict(zip(metric_names, results))
    
    def save_model_info(self):
        """Save model architecture and info"""
        info_path = os.path.join(
            self.config['paths'].get('checkpoint_dir', 'models/checkpoints'),
            f'model_info_{self.model_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        )
        save_model_info(self.model, info_path)
        print(f"\n💾 Model info saved to {info_path}")
    
    def plot_training_history(self):
        """Plot training history"""
        try:
            import matplotlib.pyplot as plt
            
            if self.history is None:
                print("No training history found")
                return
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Plot accuracy
            axes[0, 0].plot(self.history.history['accuracy'], label='Train Accuracy', linewidth=2)
            axes[0, 0].plot(self.history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
            axes[0, 0].set_title('Model Accuracy - CNN-MLP', fontsize=14)
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Plot loss
            axes[0, 1].plot(self.history.history['loss'], label='Train Loss', linewidth=2)
            axes[0, 1].plot(self.history.history['val_loss'], label='Val Loss', linewidth=2)
            axes[0, 1].set_title('Model Loss - CNN-MLP', fontsize=14)
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Plot learning rate
            if 'lr' in self.history.history:
                axes[1, 0].plot(self.history.history['lr'], linewidth=2, color='green')
                axes[1, 0].set_title('Learning Rate Over Time', fontsize=14)
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Learning Rate')
                axes[1, 0].set_yscale('log')
                axes[1, 0].grid(True, alpha=0.3)
            
            # Plot precision and recall if available
            if 'precision' in self.history.history and 'recall' in self.history.history:
                axes[1, 1].plot(self.history.history['precision'], label='Precision', linewidth=2)
                axes[1, 1].plot(self.history.history['recall'], label='Recall', linewidth=2)
                if 'val_precision' in self.history.history:
                    axes[1, 1].plot(self.history.history['val_precision'], 
                                   label='Val Precision', linestyle='--', linewidth=2)
                if 'val_recall' in self.history.history:
                    axes[1, 1].plot(self.history.history['val_recall'], 
                                   label='Val Recall', linestyle='--', linewidth=2)
                axes[1, 1].set_title('Precision & Recall - CNN-MLP', fontsize=14)
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Score')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save plot
            os.makedirs('logs', exist_ok=True)
            plot_path = os.path.join('logs', f'training_plot_{self.model_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"📊 Training plot saved to {plot_path}")
            
            plt.show()
            
        except ImportError:
            print("matplotlib not installed. Skipping plots.")
        except Exception as e:
            print(f"Could not plot history: {e}")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train emotion recognition model using CNN-MLP')
    parser.add_argument('--model_type', type=str, default='full', 
                       choices=['full', 'lightweight', 'simple'],
                       help='Model type: full, lightweight, or simple')
    parser.add_argument('--config', type=str, default='config/model_config.yaml', 
                       help='Config file path')
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("🚀 EMOTION RECOGNITION TRAINING - CNN-MLP")
    print("=" * 60)
    print(f"📅 Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📋 Model type: {args.model_type}")
    print(f"⚙️  Config: {args.config}")
    print("=" * 60)
    
    # Initialize trainer
    trainer = EmotionTrainer(
        config_path=args.config,
        model_type=args.model_type
    )
    
    try:
        # Prepare data
        trainer.prepare_data()
        
        # Build and train model
        trainer.build_model()
        trainer.train()
        
        # Evaluate
        trainer.evaluate()
        
        # Save model info
        trainer.save_model_info()
        
        # Plot history
        trainer.plot_training_history()
        
        print("\n" + "=" * 60)
        print("✅ TRAINING PIPELINE COMPLETE")
        print(f"🏁 End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        raise

if __name__ == "__main__":
    main()
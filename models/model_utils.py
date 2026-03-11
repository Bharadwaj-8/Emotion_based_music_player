"""
Utility functions for model operations
"""

import tensorflow as tf
import numpy as np
import json
import os
from datetime import datetime

def count_parameters(model):
    """Count trainable and non-trainable parameters"""
    # For TensorFlow 2.x - use .shape instead of .get_shape()
    trainable = np.sum([np.prod(v.shape) for v in model.trainable_variables])
    non_trainable = np.sum([np.prod(v.shape) for v in model.non_trainable_variables])
    
    return {
        'trainable': int(trainable),
        'non_trainable': int(non_trainable),
        'total': int(trainable + non_trainable)
    }

def get_flops(model):
    """Calculate FLOPs for the model"""
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        concrete = tf.function(lambda x: model(x))
        concrete_func = concrete.get_concrete_function(
            [tf.TensorSpec([1, *model.input_shape[1:]])]
        )
        frozen_func = convert_variables_to_constants_v2(concrete_func)
        run_meta = tf.compat.v1.RunMetadata()
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        flops = tf.compat.v1.profiler.profile(
            graph=frozen_func.graph, run_meta=run_meta, cmd="scope", options=opts
        )
        return flops.total_float_ops
    except Exception as e:
        print(f"Could not calculate FLOPs: {e}")
        return None

def save_model_info(model, filepath):
    """Save model architecture and info to JSON"""
    info = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'layers': len(model.layers),
        'parameters': count_parameters(model),
        'input_shape': str(model.input_shape),
        'output_shape': str(model.output_shape),
        'model_type': 'CNN-MLP Hybrid',  # Updated from 'CNN-Transformer'
        'layer_details': []
    }
    
    for layer in model.layers:
        layer_info = {
            'name': layer.name,
            'class': layer.__class__.__name__,
            'params': layer.count_params()
        }
        
        # Handle output_shape safely (InputLayer doesn't have output_shape)
        if layer.__class__.__name__ == 'InputLayer':
            # InputLayer doesn't have output_shape, use batch_input_shape
            if hasattr(layer, 'batch_input_shape'):
                layer_info['output_shape'] = str(layer.batch_input_shape)
            else:
                layer_info['output_shape'] = 'Input layer'
        else:
            # Regular layers have output_shape
            if hasattr(layer, 'output_shape'):
                layer_info['output_shape'] = str(layer.output_shape)
            else:
                layer_info['output_shape'] = 'Unknown'
        
        # Also try to get input_shape for completeness
        if hasattr(layer, 'input_shape'):
            layer_info['input_shape'] = str(layer.input_shape)
        elif hasattr(layer, 'batch_input_shape'):
            layer_info['input_shape'] = str(layer.batch_input_shape)
        
        # Add activation info for Dense layers (common in MLP)
        if layer.__class__.__name__ == 'Dense' and hasattr(layer, 'activation'):
            layer_info['activation'] = layer.activation.__name__
        
        info['layer_details'].append(layer_info)
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(info, f, indent=2)
    
    return info

def create_checkpoint_callback(checkpoint_dir='models/trained/checkpoints'):
    """Create checkpoint callback"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    return tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(checkpoint_dir, 'checkpoint-{epoch:02d}-{val_accuracy:.4f}.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )

def get_lr_schedule(initial_lr=0.001, decay_steps=1000, decay_rate=0.9):
    """Get learning rate schedule"""
    return tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=initial_lr,
        decay_steps=decay_steps,
        decay_rate=decay_rate,
        staircase=True
    )

def freeze_layers(model, num_layers_to_freeze=0):
    """Freeze first N layers of model"""
    for i, layer in enumerate(model.layers):
        if i < num_layers_to_freeze:
            layer.trainable = False
        else:
            layer.trainable = True
    
    return model

def unfreeze_all_layers(model):
    """Unfreeze all layers"""
    for layer in model.layers:
        layer.trainable = True
    
    return model

# New utility function specifically for CNN-MLP models
def get_cnn_mlp_model_summary(model):
    """Get detailed summary of CNN-MLP model architecture"""
    if not model:
        return "No model provided"
    
    summary = {
        'total_layers': len(model.layers),
        'cnn_layers': 0,
        'mlp_layers': 0,
        'pooling_layers': 0,
        'dropout_layers': 0,
        'batch_norm_layers': 0
    }
    
    for layer in model.layers:
        class_name = layer.__class__.__name__
        if 'Conv2D' in class_name:
            summary['cnn_layers'] += 1
        elif 'Dense' in class_name:
            summary['mlp_layers'] += 1
        elif 'Pooling' in class_name:
            summary['pooling_layers'] += 1
        elif 'Dropout' in class_name:
            summary['dropout_layers'] += 1
        elif 'BatchNormalization' in class_name:
            summary['batch_norm_layers'] += 1
    
    return summary

def plot_cnn_mlp_architecture(model, save_path=None):
    """Plot CNN-MLP model architecture (if graphviz is installed)"""
    try:
        from tensorflow.keras.utils import plot_model
        if save_path:
            plot_model(model, to_file=save_path, show_shapes=True, show_layer_names=True)
            print(f"Model architecture saved to {save_path}")
        else:
            plot_model(model, show_shapes=True, show_layer_names=True)
    except ImportError:
        print("Graphviz not installed. Install with: pip install graphviz pydot")
    except Exception as e:
        print(f"Could not plot model: {e}")
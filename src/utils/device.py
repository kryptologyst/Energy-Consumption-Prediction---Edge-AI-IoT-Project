"""Utility functions for deterministic seeding and device management."""

import os
import random
from typing import Optional, Union

import numpy as np
import torch
import tensorflow as tf


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds for all random number generators.
    
    Args:
        seed: Random seed value.
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # TensorFlow
    tf.random.set_seed(seed)
    
    # Environment variables for additional determinism
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def get_device(device: Optional[str] = None) -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification. If None, auto-detect.
        
    Returns:
        PyTorch device object.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"  # Apple Silicon
        else:
            device = "cpu"
    
    return torch.device(device)


def get_tf_device(device: Optional[str] = None) -> str:
    """Get the appropriate TensorFlow device.
    
    Args:
        device: Device specification. If None, auto-detect.
        
    Returns:
        TensorFlow device string.
    """
    if device is None:
        if tf.config.list_physical_devices("GPU"):
            device = "/GPU:0"
        else:
            device = "/CPU:0"
    
    return device


def configure_tf_gpu_memory(gpu_memory_fraction: float = 0.5) -> None:
    """Configure TensorFlow GPU memory usage.
    
    Args:
        gpu_memory_fraction: Fraction of GPU memory to allocate.
    """
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(
                    memory_limit=int(gpu_memory_fraction * 1024)
                )]
            )
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")


def get_model_size_mb(model: Union[torch.nn.Module, tf.keras.Model]) -> float:
    """Calculate model size in megabytes.
    
    Args:
        model: PyTorch or TensorFlow model.
        
    Returns:
        Model size in MB.
    """
    if isinstance(model, torch.nn.Module):
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size = param_size + buffer_size
    elif isinstance(model, tf.keras.Model):
        total_size = model.count_params() * 4  # Assuming float32
    else:
        raise ValueError("Unsupported model type")
    
    return total_size / (1024 * 1024)  # Convert to MB


def format_time(seconds: float) -> str:
    """Format time duration in a human-readable format.
    
    Args:
        seconds: Time in seconds.
        
    Returns:
        Formatted time string.
    """
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"

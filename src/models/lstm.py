"""LSTM model for energy consumption prediction with compression support."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
import numpy as np


class EnergyLSTM(nn.Module):
    """LSTM model for energy consumption prediction."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
        output_size: int = 1,
        bidirectional: bool = False
    ):
        """Initialize the LSTM model.
        
        Args:
            input_size: Number of input features.
            hidden_size: Number of hidden units in LSTM.
            num_layers: Number of LSTM layers.
            dropout: Dropout rate.
            output_size: Number of output features.
            bidirectional: Whether to use bidirectional LSTM.
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output layer
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(lstm_output_size, output_size)
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).
            
        Returns:
            Output tensor of shape (batch_size, output_size).
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Take the last output
        last_output = lstm_out[:, -1, :]
        
        # Apply dropout and fully connected layer
        output = self.dropout_layer(last_output)
        output = self.fc(output)
        
        return output
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary with model information.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),  # Assuming float32
            "architecture": "LSTM",
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional
        }


class CompressedEnergyLSTM(EnergyLSTM):
    """Compressed version of EnergyLSTM with quantization and pruning support."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
        output_size: int = 1,
        bidirectional: bool = False,
        compression_config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the compressed LSTM model.
        
        Args:
            input_size: Number of input features.
            hidden_size: Number of hidden units in LSTM.
            num_layers: Number of LSTM layers.
            dropout: Dropout rate.
            output_size: Number of output features.
            bidirectional: Whether to use bidirectional LSTM.
            compression_config: Compression configuration.
        """
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            output_size=output_size,
            bidirectional=bidirectional
        )
        
        self.compression_config = compression_config or {}
        self.is_quantized = False
        self.is_pruned = False
        
    def quantize_model(self, calibration_data: Optional[torch.Tensor] = None) -> None:
        """Apply quantization to the model.
        
        Args:
            calibration_data: Data for calibration (optional).
        """
        try:
            import torch.quantization as quant
            
            # Set model to eval mode for quantization
            self.eval()
            
            # Apply dynamic quantization
            self.lstm = quant.quantize_dynamic(
                self.lstm, 
                {nn.Linear}, 
                dtype=torch.qint8
            )
            
            self.fc = quant.quantize_dynamic(
                self.fc,
                {nn.Linear},
                dtype=torch.qint8
            )
            
            self.is_quantized = True
            print("Model quantized successfully")
            
        except ImportError:
            print("PyTorch quantization not available")
        except Exception as e:
            print(f"Quantization failed: {e}")
    
    def prune_model(self, sparsity: float = 0.5) -> None:
        """Apply pruning to the model.
        
        Args:
            sparsity: Target sparsity level.
        """
        try:
            import torch.nn.utils.prune as prune
            
            # Prune LSTM layers
            for name, module in self.lstm.named_modules():
                if isinstance(module, nn.Linear):
                    prune.l1_unstructured(module, name='weight', amount=sparsity)
                    prune.remove(module, 'weight')
            
            # Prune fully connected layer
            prune.l1_unstructured(self.fc, name='weight', amount=sparsity)
            prune.remove(self.fc, 'weight')
            
            self.is_pruned = True
            print(f"Model pruned with {sparsity:.1%} sparsity")
            
        except ImportError:
            print("PyTorch pruning not available")
        except Exception as e:
            print(f"Pruning failed: {e}")
    
    def compress_model(self, compression_config: Dict[str, Any]) -> None:
        """Apply compression techniques based on configuration.
        
        Args:
            compression_config: Compression configuration.
        """
        if compression_config.get("quantization", {}).get("enabled", False):
            self.quantize_model()
        
        if compression_config.get("pruning", {}).get("enabled", False):
            sparsity = compression_config["pruning"].get("sparsity", 0.5)
            self.prune_model(sparsity)
    
    def get_compression_info(self) -> Dict[str, Any]:
        """Get compression information.
        
        Returns:
            Dictionary with compression information.
        """
        info = self.get_model_info()
        info.update({
            "is_quantized": self.is_quantized,
            "is_pruned": self.is_pruned,
            "compression_config": self.compression_config
        })
        return info


class TinyEnergyLSTM(nn.Module):
    """Ultra-lightweight LSTM for edge deployment."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 8,
        output_size: int = 1
    ):
        """Initialize the tiny LSTM model.
        
        Args:
            input_size: Number of input features.
            hidden_size: Number of hidden units (kept small for edge).
            output_size: Number of output features.
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Single LSTM layer with minimal parameters
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        # Single linear layer
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).
            
        Returns:
            Output tensor of shape (batch_size, output_size).
        """
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary with model information.
        """
        total_params = sum(p.numel() for p in self.parameters())
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": total_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),
            "architecture": "TinyLSTM",
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "optimized_for": "edge_deployment"
        }

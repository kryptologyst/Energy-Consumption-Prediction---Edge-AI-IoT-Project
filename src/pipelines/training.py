"""Training pipeline for energy consumption prediction models."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import time
from tqdm import tqdm
import logging

from ..models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM
from ..utils.device import get_device, format_time


class ModelTrainer:
    """Trainer class for energy consumption prediction models."""
    
    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the trainer.
        
        Args:
            model: PyTorch model to train.
            device: Device to use for training.
            config: Training configuration.
        """
        self.model = model
        self.device = get_device(device)
        self.model.to(self.device)
        
        self.config = config or {}
        self.optimizer = None
        self.criterion = None
        self.scheduler = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def setup_training(self) -> None:
        """Setup optimizer, criterion, and scheduler."""
        # Optimizer
        optimizer_name = self.config.get("optimizer", "adam")
        learning_rate = self.config.get("learning_rate", 0.001)
        
        if optimizer_name.lower() == "adam":
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_name.lower() == "sgd":
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        elif optimizer_name.lower() == "adamw":
            self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        # Loss function
        loss_name = self.config.get("loss", "mse")
        if loss_name.lower() == "mse":
            self.criterion = nn.MSELoss()
        elif loss_name.lower() == "mae":
            self.criterion = nn.L1Loss()
        elif loss_name.lower() == "huber":
            self.criterion = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_name}")
        
        # Learning rate scheduler
        if self.config.get("scheduler", {}).get("enabled", False):
            scheduler_config = self.config["scheduler"]
            if scheduler_config["type"] == "step":
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=scheduler_config.get("step_size", 30),
                    gamma=scheduler_config.get("gamma", 0.1)
                )
            elif scheduler_config["type"] == "plateau":
                self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode="min",
                    factor=scheduler_config.get("factor", 0.5),
                    patience=scheduler_config.get("patience", 10)
                )
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> float:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader.
            epoch: Current epoch number.
            
        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get("gradient_clipping", {}).get("enabled", False):
                max_norm = self.config["gradient_clipping"]["max_norm"]
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.6f}"})
        
        return total_loss / num_batches
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> float:
        """Validate the model.
        
        Args:
            val_loader: Validation data loader.
            
        Returns:
            Average validation loss.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                total_loss += loss.item()
        
        return total_loss / num_batches
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """Train the model.
        
        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            epochs: Number of epochs to train.
            
        Returns:
            Training history.
        """
        epochs = epochs or self.config.get("epochs", 50)
        early_stopping_patience = self.config.get("early_stopping", {}).get("patience", 10)
        
        self.setup_training()
        
        start_time = time.time()
        patience_counter = 0
        
        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(epochs):
            # Training
            train_loss = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss = None
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                self.val_losses.append(val_loss)
                
                # Early stopping
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_model_state = self.model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # Learning rate scheduling
                if self.scheduler is not None:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()
            
            # Logging
            elapsed_time = time.time() - start_time
            lr = self.optimizer.param_groups[0]['lr']
            
            log_msg = f"Epoch {epoch+1}/{epochs} - "
            log_msg += f"Train Loss: {train_loss:.6f}"
            if val_loss is not None:
                log_msg += f", Val Loss: {val_loss:.6f}"
            log_msg += f", LR: {lr:.2e}, Time: {format_time(elapsed_time)}"
            
            self.logger.info(log_msg)
            
            # Early stopping check
            if patience_counter >= early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            self.logger.info("Restored best model state")
        
        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {format_time(total_time)}")
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "total_time": total_time
        }
    
    def evaluate(
        self,
        test_loader: DataLoader,
        metrics: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader.
            metrics: List of metrics to compute.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        metrics = metrics or ["mse", "mae", "rmse"]
        
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                predictions.extend(output.cpu().numpy())
                targets.extend(target.cpu().numpy())
        
        predictions = np.array(predictions)
        targets = np.array(targets)
        
        results = {}
        
        if "mse" in metrics:
            results["mse"] = np.mean((predictions - targets) ** 2)
        if "mae" in metrics:
            results["mae"] = np.mean(np.abs(predictions - targets))
        if "rmse" in metrics:
            results["rmse"] = np.sqrt(np.mean((predictions - targets) ** 2))
        if "mape" in metrics:
            results["mape"] = np.mean(np.abs((targets - predictions) / targets)) * 100
        
        return results
    
    def save_model(self, path: str) -> None:
        """Save the trained model.
        
        Args:
            path: Path to save the model.
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }, path)
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str) -> None:
        """Load a trained model.
        
        Args:
            path: Path to load the model from.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint.get('config', {})
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.logger.info(f"Model loaded from {path}")


def create_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 16,
    validation_split: float = 0.2
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders for training, validation, and testing.
    
    Args:
        X_train: Training input data.
        y_train: Training target data.
        X_test: Test input data.
        y_test: Test target data.
        batch_size: Batch size for data loaders.
        validation_split: Fraction of training data to use for validation.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test)
    
    # Split training data into train and validation
    train_size = int(len(X_train_tensor) * (1 - validation_split))
    val_size = len(X_train_tensor) - train_size
    
    X_train_split, X_val_split = torch.split(X_train_tensor, [train_size, val_size])
    y_train_split, y_val_split = torch.split(y_train_tensor, [train_size, val_size])
    
    # Create datasets
    train_dataset = TensorDataset(X_train_split, y_train_split)
    val_dataset = TensorDataset(X_val_split, y_val_split)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

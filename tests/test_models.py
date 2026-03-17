"""Unit tests for the energy consumption prediction project."""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM
from utils.data import EnergyDataGenerator, DataPreprocessor
from utils.device import set_deterministic_seed, get_device
from pipelines.training import ModelTrainer, create_data_loaders
from pipelines.evaluation import PerformanceProfiler, ModelEvaluator


class TestEnergyLSTM:
    """Test cases for EnergyLSTM model."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = EnergyLSTM(input_size=1, hidden_size=32, num_layers=1)
        assert model.input_size == 1
        assert model.hidden_size == 32
        assert model.num_layers == 1
    
    def test_forward_pass(self):
        """Test forward pass."""
        model = EnergyLSTM(input_size=1, hidden_size=32, num_layers=1)
        input_tensor = torch.randn(2, 30, 1)  # batch_size=2, seq_len=30, input_size=1
        
        output = model(input_tensor)
        
        assert output.shape == (2, 1)  # batch_size=2, output_size=1
        assert not torch.isnan(output).any()
    
    def test_model_info(self):
        """Test model info method."""
        model = EnergyLSTM(input_size=1, hidden_size=32, num_layers=1)
        info = model.get_model_info()
        
        assert "total_parameters" in info
        assert "model_size_mb" in info
        assert "architecture" in info
        assert info["architecture"] == "LSTM"


class TestCompressedEnergyLSTM:
    """Test cases for CompressedEnergyLSTM model."""
    
    def test_compression_config(self):
        """Test compression configuration."""
        compression_config = {
            "quantization": {"enabled": True},
            "pruning": {"enabled": True, "sparsity": 0.5}
        }
        
        model = CompressedEnergyLSTM(
            input_size=1,
            hidden_size=32,
            compression_config=compression_config
        )
        
        assert model.compression_config == compression_config
        assert not model.is_quantized
        assert not model.is_pruned
    
    def test_forward_pass(self):
        """Test forward pass."""
        model = CompressedEnergyLSTM(input_size=1, hidden_size=32)
        input_tensor = torch.randn(1, 30, 1)
        
        output = model(input_tensor)
        
        assert output.shape == (1, 1)
        assert not torch.isnan(output).any()


class TestTinyEnergyLSTM:
    """Test cases for TinyEnergyLSTM model."""
    
    def test_tiny_model_size(self):
        """Test that tiny model has fewer parameters."""
        tiny_model = TinyEnergyLSTM(input_size=1, hidden_size=8)
        baseline_model = EnergyLSTM(input_size=1, hidden_size=32)
        
        tiny_params = sum(p.numel() for p in tiny_model.parameters())
        baseline_params = sum(p.numel() for p in baseline_model.parameters())
        
        assert tiny_params < baseline_params
    
    def test_forward_pass(self):
        """Test forward pass."""
        model = TinyEnergyLSTM(input_size=1, hidden_size=8)
        input_tensor = torch.randn(1, 30, 1)
        
        output = model(input_tensor)
        
        assert output.shape == (1, 1)
        assert not torch.isnan(output).any()


class TestDataGenerator:
    """Test cases for data generation."""
    
    def test_data_generation(self):
        """Test data generation."""
        generator = EnergyDataGenerator(days=7, noise_level=0.1)
        df = generator.generate_data()
        
        assert len(df) == 7 * 24  # 7 days * 24 hours
        assert "timestamp" in df.columns
        assert "energy_consumption" in df.columns
        assert df["energy_consumption"].min() >= 0  # Energy should be non-negative
    
    def test_daily_pattern(self):
        """Test daily pattern generation."""
        generator = EnergyDataGenerator()
        pattern = generator.generate_daily_pattern()
        
        assert len(pattern) == 24  # 24 hours
        assert pattern.min() >= 0
        assert pattern.max() <= 2  # Reasonable upper bound


class TestDataPreprocessor:
    """Test cases for data preprocessing."""
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor(window_size=30, prediction_horizon=1)
        
        assert preprocessor.window_size == 30
        assert preprocessor.prediction_horizon == 1
        assert not preprocessor.is_fitted
    
    def test_scaler_fitting(self):
        """Test scaler fitting."""
        preprocessor = DataPreprocessor()
        data = np.random.randn(100)
        
        preprocessor.fit_scaler(data)
        
        assert preprocessor.is_fitted
    
    def test_data_transformation(self):
        """Test data transformation."""
        preprocessor = DataPreprocessor()
        data = np.random.randn(100)
        
        preprocessor.fit_scaler(data)
        transformed = preprocessor.transform(data)
        inverse_transformed = preprocessor.inverse_transform(transformed)
        
        np.testing.assert_array_almost_equal(data, inverse_transformed, decimal=5)
    
    def test_sequence_creation(self):
        """Test sequence creation."""
        preprocessor = DataPreprocessor(window_size=5, prediction_horizon=1)
        data = np.random.randn(20)
        
        X, y = preprocessor.create_sequences(data)
        
        assert X.shape[1] == 5  # window_size
        assert y.shape[1] == 1  # prediction_horizon
        assert len(X) == len(y)
        assert len(X) == 20 - 5 - 1 + 1  # Correct number of sequences


class TestModelTrainer:
    """Test cases for model training."""
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        model = EnergyLSTM(input_size=1, hidden_size=16)
        trainer = ModelTrainer(model, device="cpu")
        
        assert trainer.model == model
        assert trainer.device.type == "cpu"
    
    def test_data_loader_creation(self):
        """Test data loader creation."""
        X_train = np.random.randn(100, 30, 1)
        y_train = np.random.randn(100, 1)
        X_test = np.random.randn(20, 30, 1)
        y_test = np.random.randn(20, 1)
        
        train_loader, val_loader, test_loader = create_data_loaders(
            X_train, y_train, X_test, y_test, batch_size=16
        )
        
        assert len(train_loader) > 0
        assert len(val_loader) > 0
        assert len(test_loader) > 0


class TestPerformanceProfiler:
    """Test cases for performance profiling."""
    
    def test_profiler_initialization(self):
        """Test profiler initialization."""
        profiler = PerformanceProfiler(device="cpu")
        
        assert profiler.device == "cpu"
    
    def test_latency_measurement(self):
        """Test latency measurement."""
        model = EnergyLSTM(input_size=1, hidden_size=16)
        profiler = PerformanceProfiler(device="cpu")
        input_tensor = torch.randn(1, 30, 1)
        
        latency_results = profiler.measure_latency(model, input_tensor, num_runs=10)
        
        assert "mean_latency_ms" in latency_results
        assert "std_latency_ms" in latency_results
        assert latency_results["mean_latency_ms"] > 0
    
    def test_memory_measurement(self):
        """Test memory measurement."""
        model = EnergyLSTM(input_size=1, hidden_size=16)
        profiler = PerformanceProfiler(device="cpu")
        input_tensor = torch.randn(1, 30, 1)
        
        memory_results = profiler.measure_memory_usage(model, input_tensor)
        
        assert "memory_used_mb" in memory_results
        assert "model_size_mb" in memory_results
        assert memory_results["memory_used_mb"] >= 0


class TestModelEvaluator:
    """Test cases for model evaluation."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = ModelEvaluator()
        
        assert evaluator.profiler is not None
    
    def test_accuracy_evaluation(self):
        """Test accuracy evaluation."""
        evaluator = ModelEvaluator()
        y_true = np.random.randn(100)
        y_pred = y_true + np.random.normal(0, 0.1, 100)  # Add small noise
        
        metrics = evaluator.evaluate_accuracy(y_true, y_pred)
        
        assert "mse" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        assert metrics["mse"] >= 0
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0


class TestDeviceUtils:
    """Test cases for device utilities."""
    
    def test_deterministic_seed(self):
        """Test deterministic seeding."""
        set_deterministic_seed(42)
        
        # Test that seeding works (no exceptions)
        assert True
    
    def test_device_detection(self):
        """Test device detection."""
        device = get_device()
        
        assert device is not None
        assert hasattr(device, 'type')


if __name__ == "__main__":
    pytest.main([__file__])

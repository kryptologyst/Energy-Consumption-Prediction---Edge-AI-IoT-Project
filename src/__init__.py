"""Energy Consumption Prediction - Edge AI & IoT Project

A modern implementation of LSTM-based energy consumption prediction
optimized for edge deployment with model compression techniques.
"""

__version__ = "1.0.0"
__author__ = "Edge AI Research Team"
__email__ = "research@edgeai.com"

# Import main classes for easy access
from .models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM
from .utils.device import set_deterministic_seed, get_device
from .utils.data import EnergyDataGenerator, DataPreprocessor
from .pipelines.training import ModelTrainer, create_data_loaders
from .pipelines.evaluation import ModelEvaluator, PerformanceProfiler

__all__ = [
    "EnergyLSTM",
    "CompressedEnergyLSTM", 
    "TinyEnergyLSTM",
    "set_deterministic_seed",
    "get_device",
    "EnergyDataGenerator",
    "DataPreprocessor",
    "ModelTrainer",
    "create_data_loaders",
    "ModelEvaluator",
    "PerformanceProfiler"
]

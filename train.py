#!/usr/bin/env python3
"""
Energy Consumption Prediction - Edge AI & IoT Project

This project implements LSTM-based energy consumption prediction optimized for edge deployment.
It includes model compression techniques, performance profiling, and comprehensive evaluation.

NOT FOR SAFETY-CRITICAL USE - This is a research/educational project.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.device import set_deterministic_seed, get_device
from utils.data import EnergyDataGenerator, DataPreprocessor
from models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM
from pipelines.training import ModelTrainer, create_data_loaders
from pipelines.evaluation import ModelEvaluator, PerformanceProfiler


def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration."""
    log_level = config.get("logging", {}).get("level", "INFO")
    log_file = config.get("logging", {}).get("file", "logs/energy_prediction.log")
    
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=config.get("logging", {}).get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_data(config: Dict[str, Any]) -> pd.DataFrame:
    """Generate synthetic energy consumption data."""
    data_config = config.get("data", {})
    synthetic_config = data_config.get("synthetic", {})
    
    generator = EnergyDataGenerator(
        days=synthetic_config.get("days", 500),
        noise_level=synthetic_config.get("noise_level", 0.2),
        seasonal_period=synthetic_config.get("seasonal_period", 30)
    )
    
    df = generator.generate_data()
    
    # Save raw data
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/energy_consumption.csv", index=False)
    
    logging.info(f"Generated {len(df)} data points")
    return df


def prepare_data(df: pd.DataFrame, config: Dict[str, Any]) -> tuple:
    """Prepare data for training."""
    data_config = config.get("data", {})
    
    preprocessor = DataPreprocessor(
        window_size=data_config.get("window_size", 30),
        prediction_horizon=data_config.get("prediction_horizon", 1),
        scaler_type="minmax"
    )
    
    X_train, y_train, X_test, y_test = preprocessor.prepare_data(
        df,
        train_split=config.get("training", {}).get("validation_split", 0.8)
    )
    
    logging.info(f"Training samples: {len(X_train)}")
    logging.info(f"Test samples: {len(X_test)}")
    
    return X_train, y_train, X_test, y_test, preprocessor


def create_models(config: Dict[str, Any]) -> Dict[str, torch.nn.Module]:
    """Create different model variants."""
    model_config = config.get("model", {})
    
    models = {}
    
    # Baseline LSTM
    models["baseline"] = EnergyLSTM(
        input_size=model_config.get("input_size", 1),
        hidden_size=model_config.get("hidden_size", 32),
        num_layers=model_config.get("num_layers", 1),
        dropout=model_config.get("dropout", 0.1),
        output_size=1
    )
    
    # Compressed LSTM
    compression_config = config.get("edge", {}).get("compression", {})
    models["compressed"] = CompressedEnergyLSTM(
        input_size=model_config.get("input_size", 1),
        hidden_size=model_config.get("hidden_size", 32),
        num_layers=model_config.get("num_layers", 1),
        dropout=model_config.get("dropout", 0.1),
        output_size=1,
        compression_config=compression_config
    )
    
    # Tiny LSTM for edge deployment
    models["tiny"] = TinyEnergyLSTM(
        input_size=model_config.get("input_size", 1),
        hidden_size=8,  # Much smaller for edge
        output_size=1
    )
    
    return models


def train_models(
    models: Dict[str, torch.nn.Module],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any]
) -> Dict[str, ModelTrainer]:
    """Train all model variants."""
    training_config = config.get("training", {})
    device = get_device()
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test, y_test,
        batch_size=training_config.get("batch_size", 16),
        validation_split=training_config.get("validation_split", 0.2)
    )
    
    trainers = {}
    
    for model_name, model in models.items():
        logging.info(f"Training {model_name} model...")
        
        trainer = ModelTrainer(model, device=device, config=training_config)
        
        # Train the model
        history = trainer.train(
            train_loader,
            val_loader,
            epochs=training_config.get("epochs", 50)
        )
        
        # Evaluate on test set
        test_metrics = trainer.evaluate(test_loader, ["mse", "mae", "rmse", "mape"])
        logging.info(f"{model_name} test metrics: {test_metrics}")
        
        # Save model
        os.makedirs("assets/models", exist_ok=True)
        model_path = f"assets/models/{model_name}_model.pth"
        trainer.save_model(model_path)
        
        trainers[model_name] = trainer
    
    return trainers


def evaluate_models(
    models: Dict[str, torch.nn.Module],
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """Evaluate all models comprehensively."""
    device = get_device()
    evaluator = ModelEvaluator()
    
    # Create sample input for performance evaluation
    sample_input = torch.FloatTensor(X_test[:1]).to(device)
    
    # Evaluate each model
    model_results = {}
    for model_name, model in models.items():
        logging.info(f"Evaluating {model_name} model...")
        
        model.to(device)
        model.eval()
        
        # Performance evaluation
        perf_results = evaluator.evaluate_performance(model, sample_input)
        
        # Accuracy evaluation
        with torch.no_grad():
            predictions = model(torch.FloatTensor(X_test).to(device)).cpu().numpy()
        
        accuracy_results = evaluator.evaluate_accuracy(y_test, predictions)
        
        # Combine results
        model_results[model_name] = {**perf_results, **accuracy_results}
    
    # Create results DataFrame
    results_df = pd.DataFrame.from_dict(model_results, orient='index')
    results_df.index.name = "model_name"
    results_df = results_df.reset_index()
    
    return results_df


def create_visualizations(
    results_df: pd.DataFrame,
    trainers: Dict[str, ModelTrainer],
    config: Dict[str, Any]
) -> None:
    """Create visualization plots."""
    os.makedirs("assets/plots", exist_ok=True)
    
    # Performance comparison
    evaluator = ModelEvaluator()
    evaluator.plot_performance_comparison(
        results_df,
        save_path="assets/plots/performance_comparison.png"
    )
    
    # Training curves
    fig, axes = plt.subplots(1, len(trainers), figsize=(5*len(trainers), 4))
    if len(trainers) == 1:
        axes = [axes]
    
    for i, (model_name, trainer) in enumerate(trainers.items()):
        axes[i].plot(trainer.train_losses, label="Training Loss")
        if trainer.val_losses:
            axes[i].plot(trainer.val_losses, label="Validation Loss")
        axes[i].set_title(f"{model_name.title()} Training Curves")
        axes[i].set_xlabel("Epoch")
        axes[i].set_ylabel("Loss")
        axes[i].legend()
        axes[i].grid(True)
    
    plt.tight_layout()
    plt.savefig("assets/plots/training_curves.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Model size vs accuracy scatter plot
    if "rmse" in results_df.columns and "model_size_mb" in results_df.columns:
        plt.figure(figsize=(8, 6))
        plt.scatter(results_df["model_size_mb"], results_df["rmse"], s=100)
        
        for i, row in results_df.iterrows():
            plt.annotate(row["model_name"], (row["model_size_mb"], row["rmse"]),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.xlabel("Model Size (MB)")
        plt.ylabel("RMSE")
        plt.title("Model Size vs Accuracy Trade-off")
        plt.grid(True)
        plt.savefig("assets/plots/size_vs_accuracy.png", dpi=300, bbox_inches='tight')
        plt.show()


def create_leaderboard(results_df: pd.DataFrame) -> pd.DataFrame:
    """Create and display performance leaderboard."""
    evaluator = ModelEvaluator()
    
    leaderboard = evaluator.create_leaderboard(results_df)
    
    print("\n" + "="*80)
    print("ENERGY CONSUMPTION PREDICTION - PERFORMANCE LEADERBOARD")
    print("="*80)
    print(leaderboard.to_string(index=False))
    print("="*80)
    
    # Save leaderboard
    leaderboard.to_csv("assets/performance_leaderboard.csv", index=False)
    
    return leaderboard


def main():
    """Main training and evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Energy Consumption Prediction")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cpu, cuda, mps)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config)
    
    # Set random seed
    set_deterministic_seed(args.seed)
    
    logging.info("Starting Energy Consumption Prediction Pipeline")
    logging.info(f"Configuration: {args.config}")
    logging.info(f"Device: {args.device or 'auto'}")
    logging.info(f"Seed: {args.seed}")
    
    try:
        # Generate data
        df = generate_data(config)
        
        # Prepare data
        X_train, y_train, X_test, y_test, preprocessor = prepare_data(df, config)
        
        # Create models
        models = create_models(config)
        
        # Train models
        trainers = train_models(models, X_train, y_train, X_test, y_test, config)
        
        # Evaluate models
        results_df = evaluate_models(models, X_test, y_test, config)
        
        # Create visualizations
        create_visualizations(results_df, trainers, config)
        
        # Create leaderboard
        leaderboard = create_leaderboard(results_df)
        
        logging.info("Pipeline completed successfully!")
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()

"""Evaluation metrics and performance analysis for energy consumption prediction."""

import time
import psutil
import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class PerformanceProfiler:
    """Profile model performance including latency, memory, and energy metrics."""
    
    def __init__(self, device: Optional[str] = None):
        """Initialize the profiler.
        
        Args:
            device: Device to profile on.
        """
        self.device = device
        self.process = psutil.Process()
        
    def measure_latency(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict[str, float]:
        """Measure model inference latency.
        
        Args:
            model: Model to profile.
            input_tensor: Input tensor for inference.
            num_runs: Number of inference runs.
            warmup_runs: Number of warmup runs.
            
        Returns:
            Dictionary with latency statistics.
        """
        model.eval()
        input_tensor = input_tensor.to(self.device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(input_tensor)
        
        # Synchronize if using GPU
        if self.device == "cuda":
            torch.cuda.synchronize()
        
        # Measure latency
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                _ = model(input_tensor)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                times.append(end_time - start_time)
        
        times = np.array(times)
        
        return {
            "mean_latency_ms": np.mean(times) * 1000,
            "std_latency_ms": np.std(times) * 1000,
            "p50_latency_ms": np.percentile(times, 50) * 1000,
            "p95_latency_ms": np.percentile(times, 95) * 1000,
            "p99_latency_ms": np.percentile(times, 99) * 1000,
            "min_latency_ms": np.min(times) * 1000,
            "max_latency_ms": np.max(times) * 1000
        }
    
    def measure_memory_usage(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor
    ) -> Dict[str, float]:
        """Measure model memory usage.
        
        Args:
            model: Model to profile.
            input_tensor: Input tensor for inference.
            
        Returns:
            Dictionary with memory statistics.
        """
        # Clear cache
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Measure baseline memory
        if self.device == "cuda":
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated() / (1024 * 1024)  # MB
        else:
            baseline_memory = self.process.memory_info().rss / (1024 * 1024)  # MB
        
        # Run inference
        model.eval()
        input_tensor = input_tensor.to(self.device)
        
        with torch.no_grad():
            _ = model(input_tensor)
        
        # Measure peak memory
        if self.device == "cuda":
            torch.cuda.synchronize()
            peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)  # MB
            memory_used = peak_memory - baseline_memory
        else:
            peak_memory = self.process.memory_info().rss / (1024 * 1024)  # MB
            memory_used = peak_memory - baseline_memory
        
        return {
            "baseline_memory_mb": baseline_memory,
            "peak_memory_mb": peak_memory,
            "memory_used_mb": memory_used,
            "model_size_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        }
    
    def measure_throughput(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        duration_seconds: float = 10.0
    ) -> Dict[str, float]:
        """Measure model throughput.
        
        Args:
            model: Model to profile.
            input_tensor: Input tensor for inference.
            duration_seconds: Duration to run throughput test.
            
        Returns:
            Dictionary with throughput statistics.
        """
        model.eval()
        input_tensor = input_tensor.to(self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(input_tensor)
        
        # Measure throughput
        start_time = time.perf_counter()
        inference_count = 0
        
        with torch.no_grad():
            while time.perf_counter() - start_time < duration_seconds:
                _ = model(input_tensor)
                inference_count += 1
        
        total_time = time.perf_counter() - start_time
        throughput_fps = inference_count / total_time
        
        return {
            "throughput_fps": throughput_fps,
            "inference_count": inference_count,
            "total_time_s": total_time,
            "avg_latency_ms": (total_time / inference_count) * 1000
        }


class ModelEvaluator:
    """Comprehensive model evaluation for energy consumption prediction."""
    
    def __init__(self, profiler: Optional[PerformanceProfiler] = None):
        """Initialize the evaluator.
        
        Args:
            profiler: Performance profiler instance.
        """
        self.profiler = profiler or PerformanceProfiler()
        
    def evaluate_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate prediction accuracy.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Dictionary with accuracy metrics.
        """
        # Flatten arrays if needed
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        metrics = {}
        
        # Regression metrics
        metrics["mse"] = mean_squared_error(y_true, y_pred)
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["rmse"] = np.sqrt(metrics["mse"])
        metrics["r2"] = r2_score(y_true, y_pred)
        
        # Percentage errors
        metrics["mape"] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        metrics["smape"] = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
        
        # Additional metrics
        metrics["max_error"] = np.max(np.abs(y_true - y_pred))
        metrics["mean_error"] = np.mean(y_true - y_pred)
        metrics["std_error"] = np.std(y_true - y_pred)
        
        return metrics
    
    def evaluate_performance(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        num_runs: int = 100
    ) -> Dict[str, Any]:
        """Evaluate model performance comprehensively.
        
        Args:
            model: Model to evaluate.
            input_tensor: Input tensor for evaluation.
            num_runs: Number of runs for latency measurement.
            
        Returns:
            Dictionary with performance metrics.
        """
        results = {}
        
        # Latency measurement
        latency_results = self.profiler.measure_latency(model, input_tensor, num_runs)
        results.update(latency_results)
        
        # Memory measurement
        memory_results = self.profiler.measure_memory_usage(model, input_tensor)
        results.update(memory_results)
        
        # Throughput measurement
        throughput_results = self.profiler.measure_throughput(model, input_tensor)
        results.update(throughput_results)
        
        # Model information
        model_info = model.get_model_info() if hasattr(model, 'get_model_info') else {}
        results.update(model_info)
        
        return results
    
    def create_performance_report(
        self,
        models: Dict[str, torch.nn.Module],
        input_tensor: torch.Tensor,
        test_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> pd.DataFrame:
        """Create a comprehensive performance report comparing multiple models.
        
        Args:
            models: Dictionary of model names and model instances.
            input_tensor: Input tensor for performance evaluation.
            test_data: Optional test data for accuracy evaluation.
            
        Returns:
            DataFrame with performance comparison.
        """
        results = []
        
        for model_name, model in models.items():
            result = {"model_name": model_name}
            
            # Performance metrics
            perf_results = self.evaluate_performance(model, input_tensor)
            result.update(perf_results)
            
            # Accuracy metrics if test data provided
            if test_data is not None:
                X_test, y_test = test_data
                model.eval()
                with torch.no_grad():
                    predictions = model(torch.FloatTensor(X_test)).numpy()
                
                accuracy_results = self.evaluate_accuracy(y_test, predictions)
                result.update(accuracy_results)
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def plot_performance_comparison(
        self,
        results_df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> None:
        """Plot performance comparison charts.
        
        Args:
            results_df: DataFrame with performance results.
            save_path: Optional path to save the plot.
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Model Performance Comparison", fontsize=16)
        
        # Latency comparison
        axes[0, 0].bar(results_df["model_name"], results_df["mean_latency_ms"])
        axes[0, 0].set_title("Mean Latency (ms)")
        axes[0, 0].set_ylabel("Latency (ms)")
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Memory usage comparison
        axes[0, 1].bar(results_df["model_name"], results_df["memory_used_mb"])
        axes[0, 1].set_title("Memory Usage (MB)")
        axes[0, 1].set_ylabel("Memory (MB)")
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Throughput comparison
        axes[0, 2].bar(results_df["model_name"], results_df["throughput_fps"])
        axes[0, 2].set_title("Throughput (FPS)")
        axes[0, 2].set_ylabel("FPS")
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Model size comparison
        axes[1, 0].bar(results_df["model_name"], results_df["model_size_mb"])
        axes[1, 0].set_title("Model Size (MB)")
        axes[1, 0].set_ylabel("Size (MB)")
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Accuracy comparison (if available)
        if "rmse" in results_df.columns:
            axes[1, 1].bar(results_df["model_name"], results_df["rmse"])
            axes[1, 1].set_title("RMSE")
            axes[1, 1].set_ylabel("RMSE")
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        # R² comparison (if available)
        if "r2" in results_df.columns:
            axes[1, 2].bar(results_df["model_name"], results_df["r2"])
            axes[1, 2].set_title("R² Score")
            axes[1, 2].set_ylabel("R²")
            axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance comparison plot saved to {save_path}")
        
        plt.show()
    
    def create_leaderboard(
        self,
        results_df: pd.DataFrame,
        metrics: List[str] = None
    ) -> pd.DataFrame:
        """Create a performance leaderboard.
        
        Args:
            results_df: DataFrame with performance results.
            metrics: List of metrics to include in leaderboard.
            
        Returns:
            DataFrame with leaderboard rankings.
        """
        if metrics is None:
            metrics = ["mean_latency_ms", "memory_used_mb", "model_size_mb", "rmse", "r2"]
        
        leaderboard = results_df[["model_name"] + metrics].copy()
        
        # Add rankings for each metric
        for metric in metrics:
            if metric in leaderboard.columns:
                if metric in ["rmse", "mean_latency_ms", "memory_used_mb", "model_size_mb"]:
                    # Lower is better
                    leaderboard[f"{metric}_rank"] = leaderboard[metric].rank(ascending=True)
                else:
                    # Higher is better
                    leaderboard[f"{metric}_rank"] = leaderboard[metric].rank(ascending=False)
        
        # Calculate overall score (average rank)
        rank_columns = [col for col in leaderboard.columns if col.endswith("_rank")]
        leaderboard["overall_score"] = leaderboard[rank_columns].mean(axis=1)
        leaderboard["overall_rank"] = leaderboard["overall_score"].rank(ascending=True)
        
        # Sort by overall rank
        leaderboard = leaderboard.sort_values("overall_rank")
        
        return leaderboard

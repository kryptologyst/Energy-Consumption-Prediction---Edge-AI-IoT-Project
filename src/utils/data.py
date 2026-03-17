"""Data generation and preprocessing utilities for energy consumption prediction."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class EnergyDataGenerator:
    """Generate synthetic energy consumption data for testing and development."""
    
    def __init__(
        self,
        days: int = 500,
        noise_level: float = 0.2,
        seasonal_period: int = 30,
        trend_strength: float = 0.1,
        peak_hours: List[int] = [8, 12, 18, 20]
    ):
        """Initialize the data generator.
        
        Args:
            days: Number of days to generate.
            noise_level: Standard deviation of noise.
            seasonal_period: Period of seasonal pattern.
            trend_strength: Strength of linear trend.
            peak_hours: Hours with higher consumption.
        """
        self.days = days
        self.noise_level = noise_level
        self.seasonal_period = seasonal_period
        self.trend_strength = trend_strength
        self.peak_hours = peak_hours
    
    def generate_daily_pattern(self) -> np.ndarray:
        """Generate daily consumption pattern.
        
        Returns:
            Array of hourly consumption values.
        """
        hours = np.arange(24)
        base_pattern = np.sin(2 * np.pi * hours / 24) * 0.5 + 0.5
        
        # Add peak hours
        for peak_hour in self.peak_hours:
            peak_strength = np.exp(-((hours - peak_hour) ** 2) / 8)
            base_pattern += peak_strength * 0.3
        
        return base_pattern
    
    def generate_data(self) -> pd.DataFrame:
        """Generate synthetic energy consumption data.
        
        Returns:
            DataFrame with timestamp and energy consumption columns.
        """
        # Generate timestamps
        timestamps = pd.date_range(
            start="2023-01-01",
            periods=self.days * 24,
            freq="H"
        )
        
        # Generate base consumption
        daily_pattern = self.generate_daily_pattern()
        base_consumption = np.tile(daily_pattern, self.days)
        
        # Add seasonal variation
        seasonal = np.sin(2 * np.pi * np.arange(len(base_consumption)) / (self.seasonal_period * 24)) * 0.3
        
        # Add trend
        trend = np.linspace(0, self.trend_strength, len(base_consumption))
        
        # Add noise
        noise = np.random.normal(0, self.noise_level, len(base_consumption))
        
        # Combine components
        energy_consumption = base_consumption + seasonal + trend + noise
        
        # Ensure positive values
        energy_consumption = np.maximum(energy_consumption, 0.1)
        
        # Create DataFrame
        df = pd.DataFrame({
            "timestamp": timestamps,
            "energy_consumption": energy_consumption,
            "day_of_week": timestamps.dayofweek,
            "hour": timestamps.hour,
            "month": timestamps.month
        })
        
        return df


class DataPreprocessor:
    """Preprocess energy consumption data for model training."""
    
    def __init__(
        self,
        window_size: int = 30,
        prediction_horizon: int = 1,
        scaler_type: str = "minmax"
    ):
        """Initialize the preprocessor.
        
        Args:
            window_size: Number of time steps to use as input.
            prediction_horizon: Number of steps to predict ahead.
            scaler_type: Type of scaler to use ('minmax' or 'standard').
        """
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        
        if scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        elif scaler_type == "standard":
            self.scaler = StandardScaler()
        else:
            raise ValueError("scaler_type must be 'minmax' or 'standard'")
        
        self.is_fitted = False
    
    def fit_scaler(self, data: np.ndarray) -> None:
        """Fit the scaler on training data.
        
        Args:
            data: Training data array.
        """
        self.scaler.fit(data.reshape(-1, 1))
        self.is_fitted = True
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler.
        
        Args:
            data: Data to transform.
            
        Returns:
            Transformed data.
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transformation")
        
        return self.scaler.transform(data.reshape(-1, 1)).flatten()
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform data.
        
        Args:
            data: Transformed data.
            
        Returns:
            Original scale data.
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before inverse transformation")
        
        return self.scaler.inverse_transform(data.reshape(-1, 1)).flatten()
    
    def create_sequences(
        self,
        data: np.ndarray,
        target_column: str = "energy_consumption"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create input sequences and targets for time series prediction.
        
        Args:
            data: Input data array.
            target_column: Name of target column (for DataFrame compatibility).
            
        Returns:
            Tuple of (X, y) arrays.
        """
        X, y = [], []
        
        for i in range(len(data) - self.window_size - self.prediction_horizon + 1):
            X.append(data[i:i + self.window_size])
            y.append(data[i + self.window_size:i + self.window_size + self.prediction_horizon])
        
        return np.array(X), np.array(y)
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        target_column: str = "energy_consumption",
        train_split: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare data for training and testing.
        
        Args:
            df: Input DataFrame.
            target_column: Name of target column.
            train_split: Fraction of data to use for training.
            
        Returns:
            Tuple of (X_train, y_train, X_test, y_test).
        """
        # Extract target values
        values = df[target_column].values
        
        # Fit scaler on training data
        train_size = int(len(values) * train_split)
        self.fit_scaler(values[:train_size])
        
        # Transform all data
        scaled_values = self.transform(values)
        
        # Create sequences
        X, y = self.create_sequences(scaled_values)
        
        # Split into train and test
        split_idx = int(len(X) * train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, y_train, X_test, y_test

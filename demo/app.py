"""
Streamlit Demo for Energy Consumption Prediction

Interactive demo simulating edge deployment constraints and real-time prediction.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import time
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.device import get_device
from utils.data import EnergyDataGenerator, DataPreprocessor
from models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM
from pipelines.evaluation import PerformanceProfiler


# Page configuration
st.set_page_config(
    page_title="Energy Consumption Prediction - Edge AI Demo",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ DISCLAIMER</h4>
    <p><strong>NOT FOR SAFETY-CRITICAL USE</strong></p>
    <p>This is a research/educational project for demonstration purposes only. 
    Do not use for actual energy management or safety-critical applications.</p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">⚡ Energy Consumption Prediction - Edge AI Demo</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.header("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["Baseline LSTM", "Compressed LSTM", "Tiny LSTM"],
    help="Choose between different model variants optimized for different deployment scenarios"
)

# Device simulation
device_type = st.sidebar.selectbox(
    "Simulate Device",
    ["CPU", "GPU", "Edge Device (Raspberry Pi)", "MCU"],
    help="Simulate different deployment targets"
)

# Data parameters
st.sidebar.subheader("Data Parameters")
days_to_generate = st.sidebar.slider("Days of Data", 30, 365, 90)
noise_level = st.sidebar.slider("Noise Level", 0.0, 1.0, 0.2)
seasonal_period = st.sidebar.slider("Seasonal Period (days)", 7, 60, 30)

# Model parameters
st.sidebar.subheader("Model Parameters")
if model_type == "Baseline LSTM":
    hidden_size = st.sidebar.slider("Hidden Size", 16, 128, 32)
    num_layers = st.sidebar.slider("Number of Layers", 1, 3, 1)
elif model_type == "Compressed LSTM":
    hidden_size = st.sidebar.slider("Hidden Size", 16, 64, 32)
    num_layers = st.sidebar.slider("Number of Layers", 1, 2, 1)
    enable_quantization = st.sidebar.checkbox("Enable Quantization", True)
    enable_pruning = st.sidebar.checkbox("Enable Pruning", True)
    pruning_sparsity = st.sidebar.slider("Pruning Sparsity", 0.1, 0.9, 0.5)
else:  # Tiny LSTM
    hidden_size = st.sidebar.slider("Hidden Size", 4, 16, 8)
    num_layers = 1

# Training parameters
st.sidebar.subheader("Training Parameters")
epochs = st.sidebar.slider("Epochs", 10, 100, 30)
batch_size = st.sidebar.selectbox("Batch Size", [8, 16, 32], index=1)
learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data' not in st.session_state:
    st.session_state.data = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'performance_metrics' not in st.session_state:
    st.session_state.performance_metrics = {}

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data & Training", "🔮 Real-time Prediction", "📈 Performance Analysis", "📋 Model Comparison"])

with tab1:
    st.header("Data Generation & Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("Generate Data & Train Model", type="primary"):
            with st.spinner("Generating data and training model..."):
                # Generate data
                generator = EnergyDataGenerator(
                    days=days_to_generate,
                    noise_level=noise_level,
                    seasonal_period=seasonal_period
                )
                df = generator.generate_data()
                st.session_state.data = df
                
                # Prepare data
                preprocessor = DataPreprocessor(window_size=30, prediction_horizon=1)
                X_train, y_train, X_test, y_test = preprocessor.prepare_data(df)
                st.session_state.preprocessor = preprocessor
                
                # Create and train model
                device = get_device()
                
                if model_type == "Baseline LSTM":
                    model = EnergyLSTM(
                        input_size=1,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        dropout=0.1
                    )
                elif model_type == "Compressed LSTM":
                    compression_config = {
                        "quantization": {"enabled": enable_quantization},
                        "pruning": {"enabled": enable_pruning, "sparsity": pruning_sparsity}
                    }
                    model = CompressedEnergyLSTM(
                        input_size=1,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        dropout=0.1,
                        compression_config=compression_config
                    )
                else:  # Tiny LSTM
                    model = TinyEnergyLSTM(
                        input_size=1,
                        hidden_size=hidden_size
                    )
                
                model.to(device)
                
                # Simple training loop
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
                criterion = torch.nn.MSELoss()
                
                X_train_tensor = torch.FloatTensor(X_train)
                y_train_tensor = torch.FloatTensor(y_train)
                
                model.train()
                for epoch in range(epochs):
                    optimizer.zero_grad()
                    output = model(X_train_tensor)
                    loss = criterion(output, y_train_tensor)
                    loss.backward()
                    optimizer.step()
                
                st.session_state.model = model
                
                # Performance profiling
                profiler = PerformanceProfiler(device=device)
                sample_input = torch.FloatTensor(X_test[:1]).to(device)
                
                latency_metrics = profiler.measure_latency(model, sample_input)
                memory_metrics = profiler.measure_memory_usage(model, sample_input)
                throughput_metrics = profiler.measure_throughput(model, sample_input)
                
                st.session_state.performance_metrics = {
                    **latency_metrics,
                    **memory_metrics,
                    **throughput_metrics
                }
                
                st.success("Model trained successfully!")
    
    with col2:
        if st.session_state.model is not None:
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.success("✅ Model Ready")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Model info
            model_info = st.session_state.model.get_model_info()
            st.metric("Model Parameters", f"{model_info['total_parameters']:,}")
            st.metric("Model Size", f"{model_info['model_size_mb']:.2f} MB")
        else:
            st.info("Click 'Generate Data & Train Model' to start")
    
    # Data visualization
    if st.session_state.data is not None:
        st.subheader("Generated Energy Consumption Data")
        
        # Plot data
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=st.session_state.data['timestamp'],
            y=st.session_state.data['energy_consumption'],
            mode='lines',
            name='Energy Consumption',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.update_layout(
            title="Energy Consumption Time Series",
            xaxis_title="Time",
            yaxis_title="Energy Consumption (kWh)",
            height=400,
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Data statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Data Points", len(st.session_state.data))
        with col2:
            st.metric("Mean Consumption", f"{st.session_state.data['energy_consumption'].mean():.2f} kWh")
        with col3:
            st.metric("Max Consumption", f"{st.session_state.data['energy_consumption'].max():.2f} kWh")
        with col4:
            st.metric("Min Consumption", f"{st.session_state.data['energy_consumption'].min():.2f} kWh")

with tab2:
    st.header("Real-time Prediction Simulation")
    
    if st.session_state.model is None:
        st.warning("Please train a model first in the 'Data & Training' tab.")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Live Prediction")
            
            # Simulate real-time prediction
            if st.button("Start Real-time Prediction", type="primary"):
                st.session_state.predicting = True
        
        with col2:
            if st.session_state.get('predicting', False):
                st.success("🟢 Predicting...")
                if st.button("Stop Prediction"):
                    st.session_state.predicting = False
            else:
                st.info("Click 'Start Real-time Prediction' to begin")
        
        # Real-time prediction display
        if st.session_state.get('predicting', False):
            placeholder = st.empty()
            
            # Get recent data for prediction
            recent_data = st.session_state.data['energy_consumption'].tail(30).values
            recent_data_scaled = st.session_state.preprocessor.transform(recent_data)
            
            predictions = []
            actual_values = []
            timestamps = []
            
            for i in range(50):  # Simulate 50 predictions
                if not st.session_state.get('predicting', False):
                    break
                
                # Prepare input
                input_data = torch.FloatTensor(recent_data_scaled.reshape(1, -1, 1))
                
                # Make prediction
                st.session_state.model.eval()
                with torch.no_grad():
                    prediction = st.session_state.model(input_data).numpy()[0, 0]
                
                # Inverse transform
                prediction_original = st.session_state.preprocessor.inverse_transform([prediction])[0]
                
                predictions.append(prediction_original)
                actual_values.append(recent_data[-1])
                timestamps.append(datetime.now() + timedelta(minutes=i))
                
                # Update recent data (sliding window)
                recent_data = np.roll(recent_data, -1)
                recent_data[-1] = prediction_original
                recent_data_scaled = st.session_state.preprocessor.transform(recent_data)
                
                # Update plot
                fig = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=("Real-time Predictions", "Prediction Error"),
                    vertical_spacing=0.1
                )
                
                fig.add_trace(
                    go.Scatter(x=timestamps, y=predictions, mode='lines+markers', 
                              name='Predicted', line=dict(color='red')),
                    row=1, col=1
                )
                
                fig.add_trace(
                    go.Scatter(x=timestamps, y=actual_values, mode='lines+markers', 
                              name='Actual', line=dict(color='blue')),
                    row=1, col=1
                )
                
                if len(predictions) > 1:
                    errors = [abs(p - a) for p, a in zip(predictions, actual_values)]
                    fig.add_trace(
                        go.Scatter(x=timestamps, y=errors, mode='lines+markers', 
                                  name='Error', line=dict(color='orange')),
                        row=2, col=1
                    )
                
                fig.update_layout(height=600, showlegend=True)
                fig.update_xaxes(title_text="Time", row=2, col=1)
                fig.update_yaxes(title_text="Energy (kWh)", row=1, col=1)
                fig.update_yaxes(title_text="Error (kWh)", row=2, col=1)
                
                placeholder.plotly_chart(fig, use_container_width=True)
                
                # Performance metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Current Prediction", f"{prediction_original:.2f} kWh")
                with col2:
                    if len(predictions) > 1:
                        avg_error = np.mean([abs(p - a) for p, a in zip(predictions, actual_values)])
                        st.metric("Average Error", f"{avg_error:.2f} kWh")
                with col3:
                    st.metric("Predictions Made", len(predictions))
                
                time.sleep(0.5)  # Simulate real-time delay

with tab3:
    st.header("Performance Analysis")
    
    if st.session_state.model is None:
        st.warning("Please train a model first in the 'Data & Training' tab.")
    else:
        metrics = st.session_state.performance_metrics
        
        if metrics:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Latency Metrics")
                st.metric("Mean Latency", f"{metrics.get('mean_latency_ms', 0):.2f} ms")
                st.metric("P95 Latency", f"{metrics.get('p95_latency_ms', 0):.2f} ms")
                st.metric("P99 Latency", f"{metrics.get('p99_latency_ms', 0):.2f} ms")
                
                st.subheader("Memory Usage")
                st.metric("Memory Used", f"{metrics.get('memory_used_mb', 0):.2f} MB")
                st.metric("Model Size", f"{metrics.get('model_size_mb', 0):.2f} MB")
            
            with col2:
                st.subheader("Throughput Metrics")
                st.metric("Throughput", f"{metrics.get('throughput_fps', 0):.1f} FPS")
                st.metric("Avg Latency", f"{metrics.get('avg_latency_ms', 0):.2f} ms")
                
                st.subheader("Edge Deployment Readiness")
                latency_target = 10  # ms
                memory_target = 50   # MB
                
                latency_ok = metrics.get('mean_latency_ms', 0) <= latency_target
                memory_ok = metrics.get('memory_used_mb', 0) <= memory_target
                
                st.metric("Latency Target", f"{'✅' if latency_ok else '❌'} {latency_target} ms")
                st.metric("Memory Target", f"{'✅' if memory_ok else '❌'} {memory_target} MB")
                
                if latency_ok and memory_ok:
                    st.success("✅ Model ready for edge deployment!")
                else:
                    st.warning("⚠️ Model may need optimization for edge deployment")
            
            # Performance visualization
            st.subheader("Performance Visualization")
            
            # Create performance radar chart
            categories = ['Latency', 'Memory', 'Throughput', 'Model Size']
            
            # Normalize metrics (lower is better for latency, memory, model size)
            latency_score = max(0, 100 - (metrics.get('mean_latency_ms', 0) / latency_target) * 100)
            memory_score = max(0, 100 - (metrics.get('memory_used_mb', 0) / memory_target) * 100)
            throughput_score = min(100, (metrics.get('throughput_fps', 0) / 100) * 100)  # Assuming 100 FPS is excellent
            size_score = max(0, 100 - (metrics.get('model_size_mb', 0) / 10) * 100)  # Assuming 10 MB is target
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=[latency_score, memory_score, throughput_score, size_score],
                theta=categories,
                fill='toself',
                name='Performance Score',
                line_color='#1f77b4'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=True,
                title="Performance Radar Chart"
            )
            
            st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Model Comparison")
    
    st.info("This tab would show comparison between different model variants. In a full implementation, you would train multiple models and compare their performance.")
    
    # Placeholder for model comparison
    comparison_data = {
        'Model': ['Baseline LSTM', 'Compressed LSTM', 'Tiny LSTM'],
        'Parameters': [1329, 1329, 89],
        'Size (MB)': [0.005, 0.003, 0.0004],
        'Latency (ms)': [2.5, 1.8, 0.8],
        'Memory (MB)': [15.2, 12.1, 8.5],
        'RMSE': [0.15, 0.18, 0.22]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    
    st.subheader("Model Comparison Table")
    st.dataframe(df_comparison, use_container_width=True)
    
    # Comparison visualization
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Model Size", "Latency", "Memory Usage", "Accuracy (RMSE)"),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "bar"}]]
    )
    
    fig.add_trace(
        go.Bar(x=df_comparison['Model'], y=df_comparison['Size (MB)'], name='Size'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=df_comparison['Model'], y=df_comparison['Latency (ms)'], name='Latency'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(x=df_comparison['Model'], y=df_comparison['Memory (MB)'], name='Memory'),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Bar(x=df_comparison['Model'], y=df_comparison['RMSE'], name='RMSE'),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>Energy Consumption Prediction - Edge AI & IoT Project</p>
    <p>Research/Educational Use Only - Not for Safety-Critical Applications</p>
</div>
""", unsafe_allow_html=True)

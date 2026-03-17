# Energy Consumption Prediction - Edge AI & IoT Project

A production-ready implementation of LSTM-based energy consumption prediction optimized for edge deployment. This project demonstrates advanced techniques in model compression, performance optimization, and edge AI deployment.

## ⚠️ DISCLAIMER

**NOT FOR SAFETY-CRITICAL USE** - This is a research/educational project for demonstration purposes only. Do not use for actual energy management or safety-critical applications.

## Features

- **Multiple Model Variants**: Baseline LSTM, Compressed LSTM, and Tiny LSTM optimized for different deployment scenarios
- **Model Compression**: Quantization and pruning techniques for edge deployment
- **Performance Profiling**: Comprehensive latency, memory, and throughput analysis
- **Interactive Demo**: Streamlit-based real-time prediction simulation
- **Production-Ready Structure**: Clean code with type hints, comprehensive testing, and proper documentation
- **Edge Optimization**: Optimized for CPU, GPU, and edge device deployment

## 📁 Project Structure

```
├── src/
│   ├── models/           # Model implementations
│   ├── pipelines/       # Training and evaluation pipelines
│   ├── utils/           # Utility functions
│   └── comms/          # Communication modules
├── configs/             # Configuration files
├── data/               # Data storage
├── assets/             # Model artifacts and plots
├── scripts/            # Deployment and utility scripts
├── tests/              # Unit tests
├── demo/               # Streamlit demo application
├── train.py            # Main training script
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Energy-Consumption-Prediction---Edge-AI-IoT-Project.git
   cd Energy-Consumption-Prediction---Edge-AI-IoT-Project
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install development dependencies** (optional):
   ```bash
   pip install pre-commit
   pre-commit install
   ```

## Quick Start

### 1. Train Models

```bash
python train.py --config configs/config.yaml
```

### 2. Run Interactive Demo

```bash
streamlit run demo/app.py
```

### 3. Custom Configuration

```bash
python train.py --config configs/config.yaml --device cuda --seed 42
```

## Model Variants

### Baseline LSTM
- **Purpose**: High-accuracy baseline model
- **Architecture**: Standard LSTM with configurable hidden size and layers
- **Use Case**: Cloud deployment, high-performance scenarios

### Compressed LSTM
- **Purpose**: Accuracy-efficiency trade-off
- **Features**: Quantization (INT8) and pruning support
- **Use Case**: Edge deployment with moderate constraints

### Tiny LSTM
- **Purpose**: Ultra-lightweight edge deployment
- **Architecture**: Minimal parameters (8 hidden units)
- **Use Case**: MCU deployment, extreme resource constraints

## 🔧 Configuration

The project uses YAML configuration files for easy customization:

### Main Configuration (`configs/config.yaml`)
```yaml
model:
  hidden_size: 32
  num_layers: 1
  dropout: 0.1

training:
  epochs: 50
  batch_size: 16
  learning_rate: 0.001

edge:
  quantization:
    enabled: false
    method: "int8"
  pruning:
    enabled: false
    sparsity: 0.5
```

### Device-Specific Configurations
- `configs/device/cpu.yaml` - CPU optimization settings
- `configs/quant/fp32.yaml` - Quantization configuration
- `configs/comms/local.yaml` - Communication settings

## Performance Metrics

The project provides comprehensive performance evaluation:

### Accuracy Metrics
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of Determination

### Efficiency Metrics
- **Latency**: P50, P95, P99 inference times
- **Memory**: Peak memory usage and model size
- **Throughput**: Frames per second
- **Energy**: Power consumption (simulated)

### Edge Deployment Targets
- **Latency**: < 10ms
- **Memory**: < 50MB
- **Model Size**: < 10MB
- **Power**: < 5W

## Edge Deployment

### Supported Targets
- **CPU**: Intel/AMD x86_64, ARM64
- **GPU**: NVIDIA Jetson, CUDA-enabled devices
- **Edge**: Raspberry Pi, NVIDIA Jetson Nano
- **MCU**: ARM Cortex-M series (with TinyLSTM)

### Export Formats
- **PyTorch**: Native `.pth` format
- **ONNX**: Cross-platform inference
- **TensorRT**: NVIDIA GPU optimization
- **OpenVINO**: Intel hardware acceleration

### Deployment Commands
```bash
# Export to ONNX
python scripts/export_onnx.py --model assets/models/baseline_model.pth

# Optimize for TensorRT
python scripts/optimize_tensorrt.py --onnx assets/models/model.onnx

# Deploy to edge device
python scripts/deploy_edge.py --target raspberry_pi
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test
pytest tests/test_models.py::test_lstm_forward
```

## Demo Application

The Streamlit demo provides:

1. **Data Generation**: Interactive parameter tuning
2. **Model Training**: Real-time training visualization
3. **Real-time Prediction**: Live prediction simulation
4. **Performance Analysis**: Comprehensive metrics dashboard
5. **Model Comparison**: Side-by-side performance comparison

### Demo Features
- **Interactive Configuration**: Adjust model parameters in real-time
- **Device Simulation**: Simulate different deployment targets
- **Performance Profiling**: Live latency and memory monitoring
- **Visualization**: Interactive plots with Plotly

## Research Applications

This project demonstrates several research areas:

### Model Compression
- **Quantization**: INT8 quantization with calibration
- **Pruning**: Magnitude-based weight pruning
- **Knowledge Distillation**: Teacher-student learning (extensible)

### Edge AI Optimization
- **Hardware-Aware Design**: Device-specific optimizations
- **Memory Management**: Efficient memory usage patterns
- **Latency Optimization**: Inference speed improvements

### Time Series Forecasting
- **LSTM Architectures**: Various LSTM configurations
- **Sequence Modeling**: Sliding window approaches
- **Feature Engineering**: Temporal feature extraction

## API Reference

### Core Classes

#### `EnergyLSTM`
```python
from src.models.lstm import EnergyLSTM

model = EnergyLSTM(
    input_size=1,
    hidden_size=32,
    num_layers=1,
    dropout=0.1
)
```

#### `ModelTrainer`
```python
from src.pipelines.training import ModelTrainer

trainer = ModelTrainer(model, device="cuda", config=config)
history = trainer.train(train_loader, val_loader)
```

#### `ModelEvaluator`
```python
from src.pipelines.evaluation import ModelEvaluator

evaluator = ModelEvaluator()
metrics = evaluator.evaluate_performance(model, input_tensor)
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add type hints to all functions
- Include docstrings for all classes and methods
- Write tests for new functionality
- Update documentation as needed

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Streamlit team for the interactive web app framework
- The open-source community for various tools and libraries

## Support

For questions and support:
- Open an issue on GitHub
- Check the documentation in the `docs/` folder
- Review the example configurations in `configs/`

## Future Enhancements

- [ ] Federated learning support
- [ ] More compression techniques (distillation, NAS)
- [ ] Additional model architectures (Transformer, CNN-LSTM)
- [ ] Real-time data streaming integration
- [ ] Cloud deployment templates
- [ ] Mobile app integration
- [ ] Advanced visualization tools
- [ ] Automated hyperparameter optimization

---

**Remember**: This is a research/educational project. Always validate models thoroughly before any real-world deployment.
# Energy-Consumption-Prediction---Edge-AI-IoT-Project

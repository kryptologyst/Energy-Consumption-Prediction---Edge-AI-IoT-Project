"""Export models to different formats for edge deployment."""

import argparse
import torch
import onnx
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.lstm import EnergyLSTM, CompressedEnergyLSTM, TinyEnergyLSTM


def export_to_onnx(model_path: str, output_path: str, input_shape: tuple = (1, 30, 1)):
    """Export PyTorch model to ONNX format.
    
    Args:
        model_path: Path to PyTorch model.
        output_path: Output path for ONNX model.
        input_shape: Input tensor shape.
    """
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu')
    model = EnergyLSTM()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(input_shape)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to ONNX: {output_path}")


def export_to_torchscript(model_path: str, output_path: str, input_shape: tuple = (1, 30, 1)):
    """Export PyTorch model to TorchScript format.
    
    Args:
        model_path: Path to PyTorch model.
        output_path: Output path for TorchScript model.
        input_shape: Input tensor shape.
    """
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu')
    model = EnergyLSTM()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(input_shape)
    
    # Export to TorchScript
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    
    print(f"Model exported to TorchScript: {output_path}")


def main():
    """Main export function."""
    parser = argparse.ArgumentParser(description="Export models for edge deployment")
    parser.add_argument("--model", type=str, required=True, help="Path to PyTorch model")
    parser.add_argument("--output", type=str, required=True, help="Output path")
    parser.add_argument("--format", type=str, choices=["onnx", "torchscript"], 
                       default="onnx", help="Export format")
    parser.add_argument("--input-shape", type=str, default="1,30,1", 
                       help="Input shape (comma-separated)")
    
    args = parser.parse_args()
    
    # Parse input shape
    input_shape = tuple(map(int, args.input_shape.split(',')))
    
    if args.format == "onnx":
        export_to_onnx(args.model, args.output, input_shape)
    elif args.format == "torchscript":
        export_to_torchscript(args.model, args.output, input_shape)


if __name__ == "__main__":
    main()

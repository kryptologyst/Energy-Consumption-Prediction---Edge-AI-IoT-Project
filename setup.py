#!/usr/bin/env python3
"""
Setup script for Energy Consumption Prediction project.
This script helps users get started quickly with the project.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True


def install_dependencies():
    """Install project dependencies."""
    return run_command("pip install -r requirements.txt", "Installing dependencies")


def run_tests():
    """Run the test suite."""
    return run_command("pytest tests/ -v", "Running tests")


def train_sample_model():
    """Train a sample model for testing."""
    return run_command("python train.py --config configs/config.yaml --epochs 5", "Training sample model")


def setup_pre_commit():
    """Setup pre-commit hooks."""
    if run_command("pip install pre-commit", "Installing pre-commit"):
        return run_command("pre-commit install", "Installing pre-commit hooks")
    return False


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup Energy Consumption Prediction project")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running tests")
    parser.add_argument("--skip-training", action="store_true", help="Skip sample model training")
    parser.add_argument("--skip-pre-commit", action="store_true", help="Skip pre-commit setup")
    
    args = parser.parse_args()
    
    print("🚀 Setting up Energy Consumption Prediction project...")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Run tests
    if not args.skip_tests:
        if not run_tests():
            print("⚠️ Tests failed, but continuing setup...")
    
    # Train sample model
    if not args.skip_training:
        if not train_sample_model():
            print("⚠️ Sample model training failed, but continuing setup...")
    
    # Setup pre-commit
    if not args.skip_pre_commit:
        setup_pre_commit()
    
    print("\n" + "=" * 60)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the interactive demo: streamlit run demo/app.py")
    print("2. Train a full model: python train.py --config configs/config.yaml")
    print("3. Export models: python scripts/export_models.py --help")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()

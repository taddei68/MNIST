# MNIST Model Comparison

A lightweight PyTorch project for comparing a simple Multi-Layer Perceptron (MLP) against a small Convolutional Neural Network (CNN) on the classic MNIST handwritten digit dataset.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org/)

## Overview

This project demonstrates how two different neural network architectures perform on the same image classification task:

- MLP: a fully connected network that flattens the input image
- CNN: a convolutional network that preserves spatial structure

The script trains both models, evaluates their accuracy, plots the training loss curves, and saves the resulting metrics for comparison.

## Features

- Downloads and loads the MNIST dataset using `torchvision`
- Trains both models with a configurable number of epochs
- Evaluates performance on the test set
- Saves model metrics to `Output/results.json`
- Saves a comparison plot to `Output/training_curves.png`
- Uses a fixed random seed for reproducible runs

## Requirements

Before running the project, ensure you have:

- Python 3.10 or newer
- `pip`
- A virtual environment (recommended)

Required packages are listed in `requirements.txt`:

- `torch`
- `torchvision`
- `matplotlib`

## Setup

Clone the repository and set up the environment:

```bash
cd C:\kode\IKT466\MNIST
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the project

From the repository root, run:

```bash
python Code\train_mnist.py
```

Optional arguments:

```bash
python Code\train_mnist.py --epochs 5 --batch-size 64 --learning-rate 0.001
```

Available arguments:

- `--epochs`: Number of training epochs (default: `5`)
- `--batch-size`: Batch size for training and evaluation (default: `64`)
- `--learning-rate`: Learning rate for the Adam optimizer (default: `0.001`)
- `--data-dir`: Path to the dataset directory (default: `Data`)
- `--output-dir`: Path for generated output files (default: `Output`)

## Output

The program writes the following files:

- `Data/MNIST/` — downloaded MNIST dataset
- `Output/results.json` — training configuration and evaluation metrics
- `Output/training_curves.png` — training loss comparison plot

## Project structure

```text
MNIST/
├── Code/
│   └── train_mnist.py
├── Data/
├── Output/
├── .gitignore
├── requirements.txt
├── README.md
└── .venv/   # local virtual environment
```

## Notes

- Training runs on GPU if CUDA is available; otherwise it falls back to CPU.
- The dataset is downloaded automatically if it is not already present.
- This project is intended for learning, experimentation, and quick architecture comparison in a classic MNIST setting.

## License

This project is provided for educational use.

# Sparse Autoencoder LSTM

Language model interpretability project by Kacper Jasiński.

## Objective

Find and name features of a character-level LSTM language model with a sparse autoencoder, and use zero ablation to test whether the model relies on them.

## Technologies

- Python 3.11
- PyTorch — Sparse autoencoder.
- [hqml](https://github.com/Kacper-Jasinski/hybrid-quantum-language-models) — Classical character-level LSTM language model.

## Project structure

```text
sparse-autoencoder-lstm/
│
├── images/
│   └── training_angles.png
│
├── scripts/
│   └── plot_training.py    # Plot how the decoder directions move
│
├── src/
│   └── saelstm/
│       ├── autoencoder.py  # Sparse autoencoder class and its loss function
│       ├── recovery.py     # Check whether the model recovers the true features
│       ├── snapshots.py    # Record the decoder weight after each epoch
│       ├── synthetic.py    # Synthetic data with known features
│       └── training.py     # Training of the sparse autoencoder
│
├── tests/
│   ├── test_autoencoder.py
│   ├── test_installation.py
│   ├── test_recovery.py
│   ├── test_snapshots.py
│   ├── test_synthetic.py
│   └── test_training.py
│
└── pyproject.toml
```

## Overview

```mermaid
flowchart LR
    data[generate_synthetic_data] -- X --> train[train_sparse_autoencoder]
    model[SparseAutoencoder] -- model --> train
    train --> history[history]
    data -- F --> match[match_features]
    train -- decoder.weight --> match
    match -- best_cosines --> count[count_recovered_features]
```

Training changes the model weights in place and returns the history: the average losses of each epoch.

## Notation

| Symbol | Meaning | Role | Shape |
|---|---|---|---|
| `F` | Feature directions, one per row | Ground truth | `(n_features, n_dimensions)` |
| `C` | Sparse true latents | Ground truth | `(n_samples, n_features)` |
| `X` | Data samples, `X = C @ F` | Model input | `(n_samples, n_dimensions)` |
| `z` | Sparse latents | Model output | `(n_samples, n_features)` |
| `x_hat` | Reconstructed input | Model output | `(n_samples, n_dimensions)` |
| `decoder.weight` | Learned feature directions, one per column | Model weights | `(n_dimensions, n_features)` |

> `n_features` can differ between the data (`F`, `C`) and the model (`z`, `decoder.weight`).

## Decoder directions during training

![Angles of decoder directions for two model seeds](images/training_angles.png)

The model is trained on synthetic data with 3 features in 2 dimensions.
Solid lines are the angles of the decoder directions, one per neuron.
Dashed lines are the angles of the true features.

Both models use the same data and settings, only the initial weights differ.
With seed 3, each neuron ends close to a different feature.
With seed 8, neuron 1 is dead: it never activates, so its direction does not change and feature 1 is not recovered.

## Installation

```bash
# Clone the repository
git clone https://github.com/Kacper-Jasinski/sparse-autoencoder-lstm.git
cd sparse-autoencoder-lstm

# Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate  # Linux

# Install PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu   # for CPU-only
# pip install torch --index-url https://download.pytorch.org/whl/cu128 # CUDA 12.8 support

# Install the package in editable mode
pip install -e .
# pip install -e ".[dev]"   # with development tools
# pip install -e ".[plot]"  # to run scripts/plot_training.py
```

## Running tests

```bash
# Requires package installed with development tools
pytest
```

## Status

The sparse autoencoder can be trained on synthetic data with known features.
In a first run it recovered 10 of 20 features at a cosine similarity threshold of 0.9.
A plot shows how the decoder directions move toward the true features during training.
The next step is to show this movement as an animated GIF.
After that, the sparse autoencoder will be applied to the LSTM language model.

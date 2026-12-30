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
├── src/
│   └── saelstm/
│       ├── autoencoder.py  # Sparse autoencoder class and its loss function
│       ├── recovery.py     # Check whether the model recovers the true features
│       ├── synthetic.py    # Synthetic data with known features
│       └── training.py     # Training of the sparse autoencoder
│
├── tests/
│   ├── test_autoencoder.py
│   ├── test_installation.py
│   ├── test_recovery.py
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

## Installation

```bash
# Clone the repository
git clone https://github.com/Kacper-Jasinski/sparse-autoencoder-lstm.git
cd sparse-autoencoder-lstm

# Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate     # Linux

# Install PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu   # for CPU-only
# pip install torch --index-url https://download.pytorch.org/whl/cu128 # CUDA 12.8 support

# Install the package in editable mode
pip install -e .
# pip install -e ".[dev]"   # with development tools
```

## Running tests

```bash
# Requires package installed with development tools
pytest
```

## Status

The sparse autoencoder can be trained on synthetic data with known features.
In a first run it recovered 10 of 20 features at a cosine similarity threshold of 0.9.
The next step is to show how the decoder directions move toward the true features during training.
After that, it will be applied to the LSTM language model.

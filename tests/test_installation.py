from importlib.metadata import version


def test_imports():
    """saelstm and hqml must import after installation."""
    import saelstm
    import hqml


def test_version():
    """Installed versions must match pyproject.toml."""
    assert version("sparse-autoencoder-lstm") == "0.1.0"
    assert version("hybrid-quantum-language-models") == "1.0.0"

import tomllib
from importlib.metadata import version
from pathlib import Path

PYPROJECT_PATH = Path(__file__).parent.parent / "pyproject.toml"


def test_imports():
    """saelstm and hqml must import after installation."""
    import saelstm
    import hqml


def test_saelstm_version_matches_pyproject():
    """Installed saelstm version must match pyproject.toml."""
    with open(PYPROJECT_PATH, "rb") as f:
        pyproject = tomllib.load(f)
    assert version("sparse-autoencoder-lstm") == pyproject["project"]["version"]


def test_hqml_version_matches_pinned_tag():
    """Installed hqml version must match the tag pinned in pyproject.toml."""
    assert version("hybrid-quantum-language-models") == "1.0.0"

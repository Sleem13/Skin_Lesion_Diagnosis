from pathlib import Path

import pytest

from skin_lesion.config import load_dataset_config


def test_project_config_has_confirmed_classes() -> None:
    config = load_dataset_config(Path("config/dataset.toml"))

    assert len(config.classes) == 14
    assert config.classes["Melanoma"] == "isic"
    assert config.classes["Monkeypox"] == "clinical"
    assert config.train_fraction == pytest.approx(0.70)

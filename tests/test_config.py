from pathlib import Path

import pytest

from skin_lesion.config import load_dataset_config


def test_project_config_has_confirmed_classes() -> None:
    config = load_dataset_config(Path("config/dataset.toml"))

    assert config.classes["Melanoma"] == "isic"
    assert len(config.classes) == 8
    assert set(config.classes.values()) == {"isic"}
    assert config.train_fraction == pytest.approx(0.70)

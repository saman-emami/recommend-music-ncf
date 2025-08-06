from dataclasses import dataclass
from typing import Sequence
import torch


@dataclass
class Config:
    # LastFM Dataset configuration
    DATASET_URL: str = (
        "http://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
    )
    DATASET_FOLDER: str = "/tmp/hetrec2011-lastfm-2k"
    DATASET_ZIP: str = "/tmp/hetrec2011-lastfm-2k.zip"

    # Model configuration parameters
    embedding_dim: int = 64
    hidden_layers: Sequence[int] = (256, 64, 32)
    dropout_rate: float = 0.3

    # Training configuration parameters
    batch_size: int = 256
    learning_rate: float = 0.001
    num_epochs: int = 5
    weight_decay: float = 1e-4
    early_stop_patience: int = 5

    # Data configuration parameters
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    negative_sampling_ratio: int = 4

    random_seed: int = 42
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

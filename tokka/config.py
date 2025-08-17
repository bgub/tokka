#!/usr/bin/env python3
"""
Configuration handling for multilingual tokenizer training.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig, OmegaConf


@dataclass
class DatasetConfig:
    """Configuration for a dataset."""

    path: str
    priority: int = 1


def load_config(
    config_path: str, cli_overrides: Optional[List[str]] = None
) -> DictConfig:
    """Load configuration from YAML file with optional CLI overrides."""
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load base configuration
    cfg = OmegaConf.load(config_path)

    # Apply CLI overrides
    if cli_overrides:
        override_cfg = OmegaConf.from_dotlist(cli_overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    return cfg


def parse_datasets_from_config(cfg: DictConfig) -> List[DatasetConfig]:
    """Parse dataset configurations from OmegaConf config."""
    datasets = []

    for dataset_cfg in cfg.datasets:
        datasets.append(
            DatasetConfig(
                path=dataset_cfg.path,
                priority=dataset_cfg.priority,
            )
        )

    return datasets


def validate_config(cfg: DictConfig) -> None:
    """Validate that the configuration has all required fields."""
    required_fields = [
        "datasets",
        "total_samples",
        "output_dir",
        "temperature",
        "vocab_size",
    ]

    for field in required_fields:
        if not hasattr(cfg, field):
            raise ValueError(f"Configuration missing required field: {field}")

    # Validate datasets
    if len(cfg.datasets) == 0:
        raise ValueError("At least one dataset must be configured")

    # Validate each dataset has required fields
    for i, dataset in enumerate(cfg.datasets):
        if not hasattr(dataset, "path"):
            raise ValueError(f"Dataset {i} missing required 'path' field")
        if not hasattr(dataset, "priority"):
            raise ValueError(f"Dataset {i} missing required 'priority' field")

    # Validate optional performance settings if present
    if hasattr(cfg, "batch_size") and cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")


def print_config_summary(cfg: DictConfig) -> None:
    """Print a summary of the loaded configuration."""
    print("🔧 Configuration loaded:")
    print(f"  Total samples: {cfg.total_samples:,}")
    print(f"  Vocabulary size: {cfg.vocab_size:,}")
    print(f"  Output directory: ./tokenizers/<hash>-{cfg.output_dir}")
    print(f"  Temperature: {cfg.temperature} (controls priority weighting)")

    # Show performance settings if configured
    if hasattr(cfg, "batch_size"):
        print(f"  Batch size: {cfg.batch_size:,} (performance setting)")

    print(f"  Datasets: {len(cfg.datasets)}")
    for i, dataset in enumerate(cfg.datasets):
        print(f"    {i + 1}. {dataset.path} (priority: {dataset.priority})")
    print()

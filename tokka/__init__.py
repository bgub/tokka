"""
Tokka - Multilingual tokenizer training toolkit.

A modern Python package for training multilingual BPE tokenizers with
comprehensive configuration support and dataset management.
"""

__version__ = "0.1.0"

# Import main functions and classes
from .config import (
    DatasetConfig,
    load_config,
    parse_datasets_from_config,
    print_config_summary,
    validate_config,
)
from .dataset_utils import (
    create_streaming_dataset,
    create_streams_from_config,
    print_dataset_summary,
)
from .tokenizer_utils import (
    create_tokenizer,
    create_trainer,
    get_special_tokens,
    save_tokenizer,
    setup_post_processor,
    test_tokenizer,
    train_tokenizer_on_data,
)

__all__ = [
    # Configuration
    "DatasetConfig",
    "load_config",
    "parse_datasets_from_config",
    "print_config_summary",
    "validate_config",
    # Dataset utilities
    "create_streams_from_config",
    "create_streaming_dataset",
    "print_dataset_summary",
    # Tokenizer utilities
    "create_tokenizer",
    "create_trainer",
    "get_special_tokens",
    "save_tokenizer",
    "setup_post_processor",
    "test_tokenizer",
    "train_tokenizer_on_data",
]

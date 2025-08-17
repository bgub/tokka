#!/usr/bin/env python3
"""
Multilingual tokenizer training with OmegaConf configuration support.

Usage:
    uv run train --config configs/tiny.yaml
    uv run train --config configs/simple.yaml total_samples=25000000
    uv run train --config configs/complex.yaml output_dir=./custom-output
"""

import argparse

from tokka.config import (
    load_config,
    parse_datasets_from_config,
    print_config_summary,
    validate_config,
)
from tokka.dataset_utils import (
    create_streaming_dataset,
    create_streams_from_config,
    print_dataset_summary,
)
from tokka.tokenizer_utils import (
    create_tokenizer,
    create_trainer,
    save_tokenizer,
    setup_post_processor,
    test_tokenizer,
    train_tokenizer_on_data,
)


def train_tokenizer_pipeline(cfg):
    """Main tokenizer training pipeline."""

    # Print configuration summary
    print_config_summary(cfg)

    # Parse datasets from config
    datasets = parse_datasets_from_config(cfg)

    # Print dataset distribution summary
    print_dataset_summary(datasets, cfg.temperature)

    # Create MosaicML Stream objects with priority-based proportions
    streams = create_streams_from_config(datasets, cfg.temperature)

    # Use memory-safe batch size - don't scale with dataset size to avoid OOM
    # These defaults work well across different hardware configurations
    default_batch_size = 2000  # Good balance of performance and memory usage

    # Allow override from config
    batch_size = getattr(cfg, "batch_size", default_batch_size)

    print(f"🚀 Using batch size: {batch_size:,} (memory-safe default)")

    # Create StreamingDataset with optimized settings
    # Use defaults for shuffle_algo (py1e) and batching_method (random) - they're already optimal
    streaming_dataset = create_streaming_dataset(
        streams=streams,
        total_samples=cfg.total_samples,
        batch_size=batch_size,
    )

    # Create tokenizer and trainer
    tokenizer = create_tokenizer()
    trainer = create_trainer(vocab_size=cfg.vocab_size)

    # Simple text extraction from StreamingDataset samples
    def simple_text_extractor():
        for batch in streaming_dataset:
            yield batch["text"]

    # Train with the simple extractor
    train_tokenizer_on_data(tokenizer, trainer, simple_text_extractor())

    # Set up post-processor
    setup_post_processor(tokenizer)

    # Save tokenizer and related files
    save_tokenizer(tokenizer, cfg)

    # Test the tokenizer
    test_tokenizer(tokenizer)


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(
        description="Train multilingual BPE tokenizer with OmegaConf configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run train --config configs/tiny.yaml
  uv run train --config configs/simple.yaml total_samples=25000000
  uv run train --config configs/complex.yaml output_dir=./custom-output

CLI overrides use dot notation:
  total_samples=1000000
  temperature=0.4
  output_dir=./my-tokenizer
  batch_size=5000                    # Custom batch size for performance

Performance Tips:
  - Larger batch sizes (1000-5000) dramatically improve loading speed
  - Default batch_size=2000 provides good performance/memory balance
  - Reduce batch_size if you encounter out-of-memory errors
        """,
    )

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )

    parser.add_argument(
        "overrides",
        nargs="*",
        help="Configuration overrides in key=value format (e.g., total_samples=1000000)",
    )

    args = parser.parse_args()

    try:
        # Load and validate configuration
        cfg = load_config(args.config, args.overrides)
        validate_config(cfg)

        print(f"🚀 Starting tokenizer training with config: {args.config}")
        if args.overrides:
            print(f"📝 CLI overrides: {args.overrides}")
        print()

        # Run the training pipeline
        train_tokenizer_pipeline(cfg)

    except Exception as e:
        print(f"❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()

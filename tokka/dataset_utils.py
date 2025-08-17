#!/usr/bin/env python3
"""
Dataset utilities for multilingual tokenizer training with MosaicML Streaming.
"""

from typing import List

from streaming import Stream, StreamingDataset

from .config import DatasetConfig


def create_streams_from_config(
    datasets: List[DatasetConfig], temperature: float
) -> List[Stream]:
    """Create MosaicML Stream objects with priority-based proportions."""

    # Calculate proportions from priorities using temperature scaling
    priorities = [dataset.priority**temperature for dataset in datasets]
    total_priority = sum(priorities)
    proportions = [priority / total_priority for priority in priorities]

    streams = []
    for dataset, proportion in zip(datasets, proportions):
        dataset_path = f"mds_datasets/{dataset.path}"

        print(f"Creating stream: {dataset.path} (proportion: {proportion:.3f})")

        try:
            stream = Stream(
                local=dataset_path,
                proportion=proportion,
            )
            streams.append(stream)
            print("  ✅ Stream created successfully")

        except Exception as e:
            print(f"  ❌ Failed to create stream: {e}")
            continue

    if not streams:
        raise RuntimeError("No datasets could be loaded successfully")

    return streams


def create_streaming_dataset(
    streams: List[Stream],
    total_samples: int,
    batch_size: int = 2000,  # Much larger default for better performance
) -> StreamingDataset:
    """
    Create a StreamingDataset with optimized settings for tokenizer training.

    Args:
        streams: List of Stream objects
        total_samples: Total number of samples per epoch
        batch_size: Batch size for the dataset (default 2000 for high performance)
    """

    print(f"🔄 Creating StreamingDataset with {len(streams)} streams...")
    print(f"   Epoch size: {total_samples:,} samples")
    print(f"   Batch size: {batch_size:,} (for high-performance processing)")
    print("   Using optimal StreamingDataset defaults for shuffle settings")

    dataset = StreamingDataset(
        streams=streams,
        epoch_size=total_samples,
        shuffle=True,
        batch_size=batch_size,
    )

    print("✅ StreamingDataset created successfully")
    return dataset


def print_dataset_summary(datasets: List[DatasetConfig], temperature: float) -> None:
    """Print a summary of the dataset configuration."""
    print("📊 Dataset Configuration:")
    print(f"   Temperature: {temperature} (priority weighting)")
    print(f"   Datasets: {len(datasets)}")

    # Calculate and display proportions
    priorities = [dataset.priority**temperature for dataset in datasets]
    total_priority = sum(priorities)

    for dataset, priority in zip(datasets, priorities):
        proportion = priority / total_priority
        dataset_name = dataset.path.split("/")[-1]
        print(f"     {dataset_name}: priority={dataset.priority} → {proportion:.1%}")
    print()

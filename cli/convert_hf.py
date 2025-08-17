#!/usr/bin/env python3
"""
Convert HuggingFace datasets to MosaicML Streaming format for tokenizer training.

This script converts HuggingFace datasets to MDS (MosaicML Data Streaming) format,
which is optimized for efficient neural network training with features like:
- Deterministic sample ordering
- Mid-epoch resumption
- High throughput streaming
- Seamless data mixing
- Parallel processing for faster conversion

Usage:
    uv run convert-hf --dataset HuggingFaceFW/fineweb --target-column text --output fineweb
    uv run convert-hf --dataset bigcode/starcoderdata --target-column content --data-dirs python,java --output starcoderdata
    uv run convert-hf --dataset HuggingFaceFW/fineweb-2 --target-column text --subsets rus_Cyrl,cmn_Hani,deu_Latn --split train --output fineweb-samples

    # Use parallel processing (recommended for multiple subsets/data-dirs)
    uv run convert-hf --dataset HuggingFaceFW/fineweb-2 --target-column text --subsets lang1,lang2,lang3 --output fineweb-2 --workers 4
"""

import argparse
import atexit
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import List, Optional, Tuple

import datasets
from streaming import MDSWriter


# Register cleanup function to run at exit
def cleanup_at_exit():
    """Cleanup function to run when the script exits."""
    try:
        import gc
        import multiprocessing
        
        # Force garbage collection
        gc.collect()
        
        # Clean up any active multiprocessing resources
        try:
            children = multiprocessing.active_children()
            for child in children:
                try:
                    child.terminate()
                    child.join(timeout=1)
                except:
                    pass
        except:
            pass
    except:
        pass


atexit.register(cleanup_at_exit)


def estimate_text_size_mb(text: str) -> float:
    """Estimate the size of text in MB (UTF-8 encoding)."""
    return len(text.encode("utf-8")) / (1024 * 1024)


def convert_single_configuration(
    args_tuple: Tuple,
) -> Tuple[str, bool, str, int, float]:
    """
    Convert a single dataset configuration to MDS format.

    Args:
        args_tuple: Tuple containing (dataset_name, target_column, output_dir, split,
                   subset, data_dir, max_size_gb, config_name, log_frequency, download_workers)

    Returns:
        Tuple of (config_name, success, error_message, sample_count, total_size_mb)
    """
    (
        dataset_name,
        target_column,
        output_dir,
        split,
        subset,
        data_dir,
        max_size_gb,
        config_name,
        log_frequency,
        download_workers,
    ) = args_tuple

    try:
        # Prepare dataset loading arguments
        load_kwargs = {"path": dataset_name, "split": split, "streaming": True}

        if subset:
            load_kwargs["name"] = subset
        elif data_dir:
            load_kwargs["data_dir"] = data_dir

        print(f"🔄 [{config_name}] Starting conversion...")
        print(f"   Dataset: {dataset_name}")
        if subset:
            print(f"   Subset: {subset}")
        elif data_dir:
            print(f"   Data dir: {data_dir}")
        print(f"   Output: {output_dir}")

        # Load dataset in streaming mode for memory efficiency
        # Note: Temporarily disabled parallel downloading due to process cleanup issues
        # TODO: Re-enable when HuggingFace datasets fixes process management
        if download_workers > 1:
            print(f"   ℹ️  Note: Using single-threaded download (parallel download disabled due to process cleanup issues)")
        
        dataset = datasets.load_dataset(**load_kwargs)

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Define the schema for MDS format
        columns = {
            "text": "str",
        }

        # Initialize counters
        total_size_mb = 0.0
        max_size_mb = max_size_gb * 1024
        sample_count = 0

        # Use MDSWriter to create streaming format with compression for better I/O performance
        with MDSWriter(out=output_dir, columns=columns, compression="zstd") as writer:
            # Process samples with simple progress reporting
            for sample in dataset:
                # Check if target column exists - handle both dict and list cases
                if isinstance(sample, dict):
                    if target_column not in sample:
                        available_columns = list(sample.keys())
                        return (
                            config_name,
                            False,
                            f"Target column '{target_column}' not found. Available: {available_columns}",
                            0,
                            0.0,
                        )
                    text = sample[target_column]
                else:
                    # Handle case where sample might be a list or other type
                    return (
                        config_name,
                        False,
                        f"Unexpected sample type: {type(sample)}. Expected dict with column '{target_column}'",
                        0,
                        0.0,
                    )

                if not isinstance(text, str):
                    # Convert to string if it's not already
                    text = str(text)

                # Skip empty texts
                if not text.strip():
                    continue

                # Estimate size and check if we've hit the limit
                text_size_mb = estimate_text_size_mb(text)

                if total_size_mb + text_size_mb > max_size_mb:
                    print(
                        f"✅ [{config_name}] Reached size limit ({max_size_gb:.1f} GB). Stopping."
                    )
                    break

                # Write sample to MDS format
                writer.write({"text": text})

                total_size_mb += text_size_mb
                sample_count += 1

                # Update progress based on log_frequency
                if sample_count % log_frequency == 0:
                    print(
                        f"   [{config_name}] Processed {sample_count:,} samples, {total_size_mb:.1f} MB"
                    )

        return (config_name, True, "", sample_count, total_size_mb)

    except Exception as e:
        return (config_name, False, str(e), 0, 0.0)
    finally:
        # Ensure any remaining processes are cleaned up
        try:
            import gc
            gc.collect()
        except:
            pass


def convert_dataset_to_mds(
    dataset_name: str,
    target_column: str,
    output_dir: str,
    split: str = "train",
    subset: Optional[str] = None,
    data_dir: Optional[str] = None,
    max_size_gb: float = 1.0,
    log_frequency: int = 20000,
    download_workers: int = 4,
) -> None:
    """
    Convert a single HuggingFace dataset configuration to MDS format.
    (Legacy function - kept for backward compatibility)
    """
    config_name = subset or data_dir or "base"
    args_tuple = (
        dataset_name,
        target_column,
        output_dir,
        split,
        subset,
        data_dir,
        max_size_gb,
        config_name,
        log_frequency,
        download_workers,
    )

    config_name, success, error_msg, sample_count, total_size_mb = (
        convert_single_configuration(args_tuple)
    )

    if success:
        print("✅ Conversion complete!")
        print(f"   📊 Samples processed: {sample_count:,}")
        print(
            f"   📏 Total size: {total_size_mb:.1f} MB ({total_size_mb / 1024:.2f} GB)"
        )
        print(f"   📁 Output: {output_dir}")
        print()
    else:
        print(f"❌ Error processing dataset: {error_msg}")
        raise RuntimeError(error_msg)


def convert_datasets_parallel(
    dataset_name: str,
    target_column: str,
    base_output_dir: str,
    configurations: List[
        Tuple[str, Optional[str]]
    ],  # [(config_type, config_value), ...]
    split: str = "train",
    max_size_gb: float = 1.0,
    max_workers: Optional[int] = None,
    log_frequency: int = 20000,
    download_workers: int = 4,
) -> None:
    """
    Convert multiple dataset configurations in parallel.

    Args:
        dataset_name: HuggingFace dataset name
        target_column: Column name containing text data
        base_output_dir: Base output directory
        configurations: List of (config_type, config_value) tuples
        split: Dataset split to use
        max_size_gb: Maximum size per configuration
        max_workers: Maximum number of parallel workers
    """
    if max_workers is None:
        max_workers = min(len(configurations), cpu_count())

    print(f"🚀 Starting parallel conversion with {max_workers} workers...")
    print(f"📋 Processing {len(configurations)} configurations")

    # Prepare arguments for each configuration
    args_list = []
    for i, (config_type, config_value) in enumerate(configurations, 1):
        # Determine output directory
        if config_value:
            # Create subdirectory for each configuration
            safe_name = config_value.replace("/", "_").replace(":", "_")
            output_dir = os.path.join(base_output_dir, safe_name)
        else:
            output_dir = base_output_dir

        # Set configuration parameters
        subset = config_value if config_type == "subset" else None
        data_dir = config_value if config_type == "data_dir" else None
        config_name = f"{i:03d}_{config_value or 'base'}"

        args_tuple = (
            dataset_name,
            target_column,
            output_dir,
            split,
            subset,
            data_dir,
            max_size_gb,
            config_name,
            log_frequency,
            download_workers,
        )
        args_list.append(args_tuple)

    # Process configurations in parallel
    start_time = time.time()
    successful_configs = []
    failed_configs = []
    total_samples = 0
    total_size_mb = 0.0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all jobs
        # Map futures to their config_name (3rd from the end of args_tuple)
        future_to_config = {
            executor.submit(convert_single_configuration, args): args[-3]
            for args in args_list
        }

        # Process completed jobs
        for future in as_completed(future_to_config):
            config_name = future_to_config[future]
            try:
                result_config_name, success, error_msg, sample_count, size_mb = (
                    future.result()
                )

                if success:
                    successful_configs.append(result_config_name)
                    total_samples += sample_count
                    total_size_mb += size_mb
                    print(
                        f"✅ [{result_config_name}] Complete: {sample_count:,} samples, "
                        f"{size_mb:.1f} MB ({size_mb / 1024:.2f} GB)"
                    )
                else:
                    failed_configs.append((result_config_name, error_msg))
                    print(f"❌ [{result_config_name}] Failed: {error_msg}")

            except Exception as e:
                failed_configs.append((config_name, str(e)))
                print(f"❌ [{config_name}] Exception: {e}")

    end_time = time.time()
    duration = end_time - start_time

    # Print summary
    print("\n" + "=" * 60)
    print("🎉 PARALLEL CONVERSION SUMMARY")
    print("=" * 60)
    print(f"⏱️  Total time: {duration:.1f} seconds ({duration / 60:.1f} minutes)")
    print(
        f"✅ Successfully converted: {len(successful_configs)}/{len(configurations)} configurations"
    )
    print(f"📊 Total samples: {total_samples:,}")
    print(f"📏 Total size: {total_size_mb:.1f} MB ({total_size_mb / 1024:.2f} GB)")
    print(f"📁 Output directory: {base_output_dir}")

    if failed_configs:
        print(f"\n❌ Failed configurations ({len(failed_configs)}):")
        for config_name, error in failed_configs:
            print(f"   • {config_name}: {error}")

    if successful_configs:
        print(f"\n✅ Successful configurations ({len(successful_configs)}):")
        for config_name in successful_configs[:10]:  # Show first 10
            print(f"   • {config_name}")
        if len(successful_configs) > 10:
            print(f"   ... and {len(successful_configs) - 10} more")


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(
        description="Convert HuggingFace datasets to MosaicML Streaming format with parallel processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert FineWeb dataset (outputs to mds_datasets/fineweb automatically)
  uv run convert-hf --dataset HuggingFaceFW/fineweb --target-column text --output fineweb
  
  # Convert StarCoder data with specific subsets (parallel processing)
  uv run convert-hf --dataset bigcode/starcoderdata --target-column content --subsets python,java,javascript --output starcoderdata --workers 4
  
  # Convert with specific data directories (parallel processing)
  uv run convert-hf --dataset HuggingFaceFW/fineweb --target-column text --data-dirs CC-MAIN-2024-10,CC-MAIN-2024-18 --output fineweb-samples --workers 2
  
  # Convert with custom split, size limit, and parallel processing
  uv run convert-hf --dataset HuggingFaceFW/fineweb-2 --target-column text --subsets rus_Cyrl,cmn_Hani,deu_Latn --split train --max-size-gb 0.5 --output fineweb-2 --workers 8

The output will be in MDS format, optimized for streaming during tokenizer training.
Each subset/data_dir will create a separate output folder.
Use --workers to control parallel processing (default: auto-detect based on CPU cores).
        """,
    )

    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        required=True,
        help="HuggingFace dataset name (e.g., 'HuggingFaceFW/fineweb')",
    )

    parser.add_argument(
        "--target-column",
        "-c",
        type=str,
        required=True,
        help="Column name containing the text data (e.g., 'text', 'content')",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="mds_datasets",
        help="Base output directory for MDS files (default: mds_datasets)",
    )

    parser.add_argument(
        "--split",
        "-s",
        type=str,
        default="train",
        help="Dataset split to use (default: train)",
    )

    parser.add_argument(
        "--subsets",
        type=str,
        help="Comma-separated list of subset names (e.g., 'python,java,javascript')",
    )

    parser.add_argument(
        "--data-dirs",
        type=str,
        help="Comma-separated list of data directories (alternative to subsets)",
    )

    parser.add_argument(
        "--max-size-gb",
        type=float,
        default=1.0,
        help="Maximum size in GB to extract from each dataset configuration (default: 1.0)",
    )

    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        help="Number of parallel workers (default: auto-detect based on CPU cores and configurations)",
    )

    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Force sequential processing instead of parallel (useful for debugging)",
    )

    parser.add_argument(
        "--log-frequency",
        type=int,
        default=20000,
        help="Log progress every N samples (default: 20000, use 1000 for more verbose output)",
    )

    parser.add_argument(
        "--download-workers",
        type=int,
        default=4,
        help="Number of parallel download workers (default: 4, increase for faster downloads)",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.subsets and args.data_dirs:
        print("❌ Error: Cannot specify both --subsets and --data-dirs")
        sys.exit(1)

    try:
        print("🚀 HuggingFace to MosaicML Streaming Dataset Converter")
        print("=" * 60)

        # Parse subsets or data_dirs
        configurations: List[Tuple[str, Optional[str]]] = []

        if args.subsets:
            subsets = [s.strip() for s in args.subsets.split(",")]
            configurations = [("subset", subset) for subset in subsets]
        elif args.data_dirs:
            data_dirs = [d.strip() for d in args.data_dirs.split(",")]
            configurations = [("data_dir", data_dir) for data_dir in data_dirs]
        else:
            # No specific configuration, use base dataset
            configurations = [("none", None)]

        print(f"📋 Processing {len(configurations)} configuration(s)")

        # Determine if we should use parallel processing
        use_parallel = len(configurations) > 1 and not args.sequential

        if use_parallel:
            # Use parallel processing for multiple configurations
            convert_datasets_parallel(
                dataset_name=args.dataset,
                target_column=args.target_column,
                base_output_dir=args.output,
                configurations=configurations,
                split=args.split,
                max_size_gb=args.max_size_gb,
                max_workers=args.workers,
                log_frequency=args.log_frequency,
                download_workers=args.download_workers,
            )
        else:
            # Use sequential processing (original behavior)
            if args.sequential and len(configurations) > 1:
                print("⚠️  Using sequential processing (--sequential flag)")

            print()
            for i, (config_type, config_value) in enumerate(configurations, 1):
                print(f"🔄 Configuration {i}/{len(configurations)}")

                # Determine output directory
                if config_value:
                    # Create subdirectory for each configuration
                    safe_name = config_value.replace("/", "_").replace(":", "_")
                    output_dir = os.path.join(args.output, safe_name)
                else:
                    output_dir = args.output

                # Set configuration parameters
                subset = config_value if config_type == "subset" else None
                data_dir = config_value if config_type == "data_dir" else None

                # Convert dataset
                convert_dataset_to_mds(
                    dataset_name=args.dataset,
                    target_column=args.target_column,
                    output_dir=output_dir,
                    split=args.split,
                    subset=subset,
                    data_dir=data_dir,
                    max_size_gb=args.max_size_gb,
                    log_frequency=args.log_frequency,
                    download_workers=args.download_workers,
                )

            print("🎉 All conversions completed successfully!")
            print(f"📁 Output base directory: {args.output}")

    except KeyboardInterrupt:
        print("\n⚠️  Conversion interrupted by user")
        cleanup_and_exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        cleanup_and_exit(1)
    
    # Clean up on successful completion and force exit to avoid lingering non-daemon threads
    cleanup_processes()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


def cleanup_processes():
    """Clean up any remaining processes."""
    try:
        import gc
        import multiprocessing
        
        # Force garbage collection
        gc.collect()
        
        # Clean up any active multiprocessing resources
        try:
            multiprocessing.active_children()  # This will clean up zombie processes
        except:
            pass
            
    except:
        pass


def cleanup_and_exit(exit_code: int = 1):
    """Clean up any remaining processes and exit."""
    cleanup_processes()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

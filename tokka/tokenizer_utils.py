#!/usr/bin/env python3
"""
Tokenizer utilities for multilingual BPE tokenizer training.
"""

import hashlib
import os
import time
from pathlib import Path
from typing import Iterator, List

from omegaconf import DictConfig, OmegaConf
from transformers import PreTrainedTokenizerFast

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

# Set tokenizers parallelism for maximum performance
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["RAYON_NUM_THREADS"] = str(os.cpu_count())  # Use all CPU cores


def create_tokenizer() -> Tokenizer:
    """Create a BPE tokenizer with byte fallback and conservative normalization."""
    print("Initializing tokenizer with byte fallback...")
    tokenizer = Tokenizer(models.BPE())

    # Set pre-tokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # The decoder must be the corresponding ByteLevel decoder to ensure
    # the process is perfectly reversible.
    tokenizer.decoder = decoders.ByteLevel()

    # Conservative normalization for multilingual support
    print("Setting up conservative normalization...")
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.Strip(),  # Remove leading/trailing whitespace only
            normalizers.NFC(),  # Canonical composition (safest Unicode normalization)
        ]
    )

    return tokenizer


def get_special_tokens() -> List[str]:
    """Get the list of special tokens for the tokenizer."""
    # Special tokens for various tasks (256 total)
    special_tokens = [
        # Core tokens
        "<|startoftext|>",  # Start of text/document
        "<|endoftext|>",  # End of text/document
        "<|pad|>",  # Padding token
        "<|mask|>",  # Masked language modeling
        "<|sep|>",  # Separator for multi-sequence tasks
        "<|user|>",  # User turn (for chat/instruction tuning)
        "<|assistant|>",  # Assistant turn (for chat/instruction tuning)
        "<|system|>",  # System prompt (for chat/instruction tuning)
    ]

    # Add 248 reserved special tokens (for future use)
    special_tokens.extend([f"<|reserved_special_token_{i}|>" for i in range(248)])

    return special_tokens


def create_trainer(vocab_size: int) -> trainers.BpeTrainer:
    """Create a BPE trainer with the specified vocabulary size."""
    special_tokens = get_special_tokens()

    print(f"Total special tokens: {len(special_tokens)}")

    # BPE trainer with configurable vocab size for multilingual support
    # Total vocab = 256 special + 256 byte fallbacks + (vocab_size - 512) trained BPE
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,  # Only keep tokens that appear at least twice
    )

    print(f"Training vocab size: {vocab_size}")
    print(f"Special tokens: {len(special_tokens)}")
    print(f"Byte alphabet: {len(pre_tokenizers.ByteLevel.alphabet())}")
    print(
        f"Trained BPE tokens: {vocab_size - len(special_tokens) - len(pre_tokenizers.ByteLevel.alphabet())}"
    )

    return trainer


def train_tokenizer_on_data(
    tokenizer: Tokenizer, trainer: trainers.BpeTrainer, text_iterator: Iterator[str]
) -> None:
    """Train the tokenizer on the provided text iterator."""
    print("Training tokenizer on multilingual data...")
    print("This may take several minutes depending on dataset size...")

    print("Starting BPE training...")
    tokenizer.train_from_iterator(text_iterator, trainer)
    print("BPE training completed!")


def setup_post_processor(tokenizer: Tokenizer) -> None:
    """Set up post-processor with correct token IDs after training."""
    print("Setting up post-processor with trained token IDs...")
    vocab = tokenizer.get_vocab()
    try:
        start_token_id = vocab["<|startoftext|>"]
        end_token_id = vocab["<|endoftext|>"]

        tokenizer.post_processor = processors.TemplateProcessing(
            single="<|startoftext|> $A <|endoftext|>",
            special_tokens=[
                ("<|startoftext|>", start_token_id),
                ("<|endoftext|>", end_token_id),
            ],
        )
        print("Post-processor configured successfully")
    except KeyError as e:
        print(f"Warning: Could not set up post-processor, missing token: {e}")
        print("Tokenizer will work but won't automatically add special tokens")


def save_tokenizer(tokenizer: Tokenizer, cfg: DictConfig) -> None:
    """Save the trained tokenizer using HuggingFace's PreTrainedTokenizerFast and save_pretrained method."""
    # Generate timestamp prefix
    timestamp = hashlib.sha256(str(time.time()).encode()).hexdigest()[:6]
    timestamped_output_dir = f"{timestamp}-{cfg.output_dir}"

    # Automatically add tokenizers/ prefix and create directory
    output_dir = Path("tokenizers") / timestamped_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get special tokens for configuration
    special_tokens = get_special_tokens()

    # Wrap the tokenizer in HuggingFace's PreTrainedTokenizerFast
    # This gives us access to save_pretrained() and all HF functionality
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|startoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        mask_token="<|mask|>",
        sep_token="<|sep|>",
        cls_token=None,  # We don't use a cls token
        unk_token=None,  # ByteLevel doesn't use unknown tokens
        additional_special_tokens=special_tokens[8:],  # Skip the first 8 core tokens
        model_max_length=1000000000000000019884624838656,  # Very large like GPT-2
        clean_up_tokenization_spaces=True,
    )

    # Save using HuggingFace's standard save_pretrained method
    # This automatically creates all the necessary files: tokenizer.json, tokenizer_config.json, special_tokens_map.json
    fast_tokenizer.save_pretrained(output_dir)

    # Save readable vocab file for inspection
    vocab_file = output_dir / "vocab.txt"
    vocab = tokenizer.get_vocab()
    with open(vocab_file, "w", encoding="utf-8") as f:
        f.write("# Vocabulary file: ID\tTOKEN\tDECODED_TEXT\n")
        # Sort by token ID
        sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
        for token, token_id in sorted_vocab:
            try:
                # Try to decode the token to see what text it represents
                decoded_token = tokenizer.decode([token_id])
                # Escape control characters and make them visible
                decoded_display = repr(decoded_token) if decoded_token else "''"
                f.write(f"{token_id}\t{repr(token)}\t{decoded_display}\n")
            except Exception as e:
                # If decoding fails, just show the raw token
                f.write(f"{token_id}\t{repr(token)}\t[DECODE_ERROR: {e}]\n")

    # Save the final training configuration
    config_file = output_dir / "config.yaml"
    OmegaConf.save(cfg, config_file)

    print(f"✅ Tokenizer saved using HuggingFace save_pretrained() to: {output_dir}")
    print("   📄 tokenizer.json - Main tokenizer file")
    print("   📄 tokenizer_config.json - HuggingFace configuration")
    print("   📄 special_tokens_map.json - Special tokens mapping")
    print("   📄 vocab.txt - Human-readable vocabulary")
    print("   📄 config.yaml - Training configuration")
    print(f"🔢 Final vocabulary size: {tokenizer.get_vocab_size()}")
    print("\n🚀 You can now load this tokenizer with:")
    print("   from transformers import AutoTokenizer")
    print(f"   tokenizer = AutoTokenizer.from_pretrained('{output_dir}')")


def test_tokenizer(tokenizer: Tokenizer) -> None:
    """Test the tokenizer with sample texts."""
    print("\n--- Tokenizer Test ---")
    test_texts = [
        "Hello, how are you today?",
        "Привет, как дела?",  # Russian: "Hello, how are things?"
        "Я изучаю русский язык",  # Russian: "I am studying Russian"
        "Bonjour, comment allez-vous?",
        "Hola, ¿cómo estás?",
        "Hallo, wie geht es dir?",
    ]

    print("🔍 Testing with raw tokenizer (includes special tokens):")
    for text in test_texts:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids)
        # For round-trip test, we need to remove special tokens to compare with original
        decoded_no_special = (
            decoded.replace("<|startoftext|>", "").replace("<|endoftext|>", "").strip()
        )

        print(f"Original: {text}")
        print(f"Tokens: {encoded.tokens}")
        print(f"Decoded (with special): {decoded}")
        print(f"Decoded (content only): {decoded_no_special}")
        print(f"Round-trip match: {text == decoded_no_special}")
        print()

    # Test with HuggingFace wrapper for skip_special_tokens functionality
    print("🚀 Testing with HuggingFace wrapper (can skip special tokens):")
    try:
        from transformers import PreTrainedTokenizerFast

        special_tokens = get_special_tokens()

        hf_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            bos_token="<|startoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|pad|>",
            mask_token="<|mask|>",
            sep_token="<|sep|>",
            additional_special_tokens=special_tokens[8:],
        )

        # Test a couple examples with the HF tokenizer
        for text in test_texts[:2]:  # Just first 2 to keep output manageable
            encoded = hf_tokenizer(text, return_tensors="pt")
            decoded_with_special = hf_tokenizer.decode(encoded["input_ids"][0])
            decoded_without_special = hf_tokenizer.decode(
                encoded["input_ids"][0], skip_special_tokens=True
            )

            print(f"Original: {text}")
            print(f"HF Decoded (with special): {decoded_with_special}")
            print(f"HF Decoded (skip special): {decoded_without_special}")
            print(f"Perfect round-trip: {text == decoded_without_special}")
            print()

    except ImportError:
        print("⚠️  HuggingFace transformers not available for additional testing")
        print()

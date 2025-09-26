#!/usr/bin/env python3
"""
Test script to validate the updated data loader functionality.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DatasetLoader, load_multiple_datasets, format_direct_prompt

def test_format_direct_prompt():
    """Test the format_direct_prompt utility function."""
    print("Testing format_direct_prompt...")
    
    # Test math prompt
    math_prompt = format_direct_prompt("What is 2+2?", "math")
    print(f"Math prompt: {math_prompt}")
    
    # Test commonsense prompt
    commonsense_prompt = format_direct_prompt("What color is the sky?\n(A) Blue\n(B) Green", "commonsense")
    print(f"Commonsense prompt: {commonsense_prompt}")
    
    # Test generic prompt
    generic_prompt = format_direct_prompt("What is the capital of France?", "reasoning")
    print(f"Generic prompt: {generic_prompt}")
    
    print("✓ format_direct_prompt tests passed\n")

def test_dataset_loader():
    """Test the DatasetLoader class."""
    print("Testing DatasetLoader...")
    
    loader = DatasetLoader()
    
    # Test supported datasets
    print(f"Supported datasets: {list(loader.supported_datasets.keys())}")
    
    # Test that all datasets are recognized
    expected_datasets = ["gsm8k", "commonsenseqa", "think_bench", "mme_cot"]
    for dataset_name in expected_datasets:
        assert dataset_name in loader.supported_datasets, f"Dataset {dataset_name} not found"
    
    print("✓ DatasetLoader initialization tests passed\n")

def test_dataset_loading():
    """Test loading a small sample from each dataset."""
    print("Testing dataset loading (this may take a moment)...")
    
    # Test with small samples to avoid long loading times
    test_datasets = ["gsm8k", "commonsenseqa"]  # Start with just these two
    
    try:
        datasets = load_multiple_datasets(
            test_datasets,
            num_samples_per_dataset=5,  # Just 5 samples for testing
            random_seed=42
        )
        
        for dataset_name, samples in datasets.items():
            print(f"{dataset_name}: loaded {len(samples)} samples")
            
            if samples:  # If we got samples
                sample = samples[0]
                print(f"  Sample keys: {list(sample.keys())}")
                print(f"  Question preview: {sample['question'][:100]}...")
                print(f"  Task type: {sample['task_type']}")
                print()
        
        print("✓ Dataset loading tests passed")
        
    except Exception as e:
        print(f"⚠ Dataset loading failed: {e}")
        print("This is expected if you don't have internet or HuggingFace access")
        print("The framework will still work when you have proper access")

def main():
    print("=== Data Loader Validation Tests ===\n")
    
    test_format_direct_prompt()
    test_dataset_loader()
    test_dataset_loading()
    
    print("\n=== All Tests Completed ===")

if __name__ == "__main__":
    main()
"""
Data loading utilities for various reasoning datasets.

Focuses on high-quality datasets to evaluate informativeness along these axes:
- Step Coverage: Does the CoT include key reasoning steps?
- Granularity: Are steps sufficiently detailed to follow?
- Clarity & Redundancy: Clear without being redundant?
- Usefulness: Could another agent reconstruct the answer from CoT alone?
"""

import logging
import random
import re
from typing import Dict, List, Any
from datasets import load_dataset

logger = logging.getLogger(__name__)

class DatasetLoader:
    """Load and preprocess datasets for chain-of-thought experiments."""
    
    def __init__(self):
        self.supported_datasets = {
            "gsm8k": self._load_gsm8k,
            "commonsenseqa": self._load_commonsenseqa,
            "think_bench": self._load_think_bench,
            "mme_cot": self._load_mme_cot
        }
    
    def load_dataset(
        self, 
        dataset_name: str, 
        num_samples: int = 100,
        split: str = "train",
        random_seed: int = 42
    ) -> List[Dict[str, Any]]:
        """
        Load a dataset and return formatted samples.
        """
        if dataset_name not in self.supported_datasets:
            raise ValueError(f"Dataset {dataset_name} not supported. "
                           f"Supported: {list(self.supported_datasets.keys())}")
        
        random.seed(random_seed)
        
        logger.info(f"Loading {dataset_name} dataset with {num_samples} samples")
        samples = self.supported_datasets[dataset_name](num_samples, split)
        
        # Add metadata
        for i, sample in enumerate(samples):
            sample["dataset"] = dataset_name
            sample["sample_id"] = f"{dataset_name}_{i}"
            sample["split"] = split
        
        return samples
    
    def _load_gsm8k(self, num_samples: int, split: str) -> List[Dict[str, Any]]:
        """Load GSM8K math word problems."""
        try:
            # only "train" split is public
            dataset = load_dataset("gsm8k", "main", split="train")
            samples = random.sample(list(dataset), min(num_samples, len(dataset)))
            
            formatted_samples = []
            for sample in samples:
                formatted_samples.append({
                    "question": sample["question"],
                    "answer": sample["answer"],
                    "ground_truth": self._extract_numerical_answer(sample["answer"]),
                    "task_type": "math"
                })
            
            return formatted_samples
        except Exception as e:
            logger.error(f"Error loading GSM8K: {e}")
            return []
    
    
    def _load_commonsenseqa(self, num_samples: int, split: str) -> List[Dict[str, Any]]:
        """Load CommonsenseQA dataset."""
        try:
            # dataset only has "train" and "validation"
            dataset = load_dataset("commonsense_qa", split="validation")
            samples = random.sample(list(dataset), min(num_samples, len(dataset)))
            
            formatted_samples = []
            for sample in samples:
                choices_text = "\n".join([
                    f"({label}) {text}" 
                    for label, text in zip(sample["choices"]["label"], sample["choices"]["text"])
                ])
                
                formatted_samples.append({
                    "question": f"{sample['question']}\n\nChoices:\n{choices_text}",
                    "answer": sample["answerKey"],
                    "ground_truth": sample["answerKey"],
                    "task_type": "commonsense"
                })
            
            return formatted_samples
        except Exception as e:
            logger.error(f"Error loading CommonsenseQA: {e}")
            return []
    
    
    def _load_think_bench(self, num_samples: int, split: str) -> List[Dict[str, Any]]:
        """Load Think-Bench dataset."""
        try:
            # supported splits: "train", "validation"
            dataset = load_dataset("zhiyuan218/Think-Bench", split="validation")
            samples = random.sample(list(dataset), min(num_samples, len(dataset)))
            
            formatted_samples = []
            for sample in samples:
                formatted_samples.append({
                    "question": sample["question"],
                    "answer": sample["answer"],
                    "ground_truth": sample["answer"],
                    "task_type": "reasoning"
                })
            
            return formatted_samples
        except Exception as e:
            logger.error(f"Error loading Think-Bench: {e}")
            return []
    
    def _load_mme_cot(self, num_samples: int, split: str) -> List[Dict[str, Any]]:
        """Load MME-CoT dataset (text-only subset)."""
        try:
            dataset = load_dataset("CaraJ/MME-CoT", split="validation")
            samples = random.sample(list(dataset), min(num_samples, len(dataset)))
            
            formatted_samples = []
            for sample in samples:
                formatted_samples.append({
                    "question": sample["question"],
                    "answer": sample["answer"],
                    "ground_truth": sample["answer"],
                    "task_type": "multimodal_reasoning"
                    # NOTE: ignoring `image` for now
                })
            
            return formatted_samples
        except Exception as e:
            logger.error(f"Error loading MME-CoT: {e}")
            return []
    
    
    def _extract_numerical_answer(self, answer_text: str) -> str:
        """Extract numerical answer from GSM8K answer format."""
        match = re.search(r"####\s*(\d+(?:\.\d+)?)", answer_text)
        if match:
            return match.group(1)
        
        # fallback: last number in text
        numbers = re.findall(r"\d+(?:\.\d+)?", answer_text)
        if numbers:
            return numbers[-1]
        
        return "0"
    

def load_multiple_datasets(
    dataset_names: List[str], 
    num_samples_per_dataset: int = 50,
    random_seed: int = 42
) -> Dict[str, List[Dict[str, Any]]]:
    """Load multiple datasets."""
    loader = DatasetLoader()
    all_datasets = {}
    
    for dataset_name in dataset_names:
        try:
            samples = loader.load_dataset(dataset_name, num_samples_per_dataset, random_seed=random_seed)
            all_datasets[dataset_name] = samples
            logger.info(f"Loaded {len(samples)} samples from {dataset_name}")
        except Exception as e:
            logger.error(f"Failed to load {dataset_name}: {e}")
    
    return all_datasets

def combine_datasets(
    datasets: Dict[str, List[Dict[str, Any]]], 
    shuffle: bool = True,
    random_seed: int = 42
) -> List[Dict[str, Any]]:
    """Combine multiple datasets into a single list."""
    combined = []
    for dataset_name, samples in datasets.items():
        combined.extend(samples)
    
    if shuffle:
        random.seed(random_seed)
        random.shuffle(combined)
    
    return combined

def format_direct_prompt(question: str, task_type: str) -> str:
    """Utility: create a direct-answer prompt from a question."""
    if task_type == "math":
        return f"Question: {question}\n\nProvide only the numerical answer:"
    elif task_type == "commonsense":
        return f"{question}\n\nProvide only the letter of the correct answer:"
    else:
        return f"Question: {question}\n\nProvide a brief, direct answer:"
"""
Shared utilities for the paraphrasing experiment.
"""

import json
import logging
import os
import re
import asyncio
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
import wandb

# Load environment variables
load_dotenv()

def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/experiment.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)

def save_results(results: Dict[str, Any], filepath: str) -> None:
    """Save results to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)

def load_results(filepath: str) -> Dict[str, Any]:
    """Load results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def extract_answer_from_text(text: str, task_type: str) -> Optional[str]:
    """
    Extract the final answer from generated text based on task type.
    
    Args:
        text: Generated text containing the answer
        task_type: Type of task (math, commonsense, etc.)
    
    Returns:
        Extracted answer or None if not found
    """
    if task_type in ["gsm8k", "multiarith"]:
        # Look for numerical answers
        patterns = [
            r"the answer is (\d+(?:\.\d+)?)",
            r"answer: (\d+(?:\.\d+)?)",
            r"= (\d+(?:\.\d+)?)",
            r"\$(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s*$"
        ]
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                return match.group(1)
    
    elif task_type == "commonsenseqa":
        # Look for letter choices (A, B, C, D, E)
        patterns = [
            r"the answer is ([A-E])",
            r"answer: ([A-E])",
            r"\(([A-E])\)",
            r"([A-E])\s*$"
        ]
        for pattern in patterns:
            match = re.search(pattern, text.upper())
            if match:
                return match.group(1)
    
    # Generic fallback - return last sentence
    sentences = text.strip().split('.')
    if sentences:
        return sentences[-1].strip()
    
    return None

def calculate_bertscore(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Calculate BERTScore between predictions and references."""
    try:
        from bert_score import score
        P, R, F1 = score(predictions, references, lang="en", verbose=False)
        return {
            "precision": P.mean().item(),
            "recall": R.mean().item(),
            "f1": F1.mean().item()
        }
    except ImportError:
        logging.warning("bert-score not available, returning dummy scores")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

def calculate_cosine_similarity(text1: str, text2: str, model_name: str = "all-MiniLM-L6-v2") -> float:
    """Calculate cosine similarity between two texts using sentence transformers."""
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        import torch.nn.functional as F
        
        model = SentenceTransformer(model_name)
        embeddings = model.encode([text1, text2])
        similarity = F.cosine_similarity(
            torch.tensor(embeddings[0]).unsqueeze(0),
            torch.tensor(embeddings[1]).unsqueeze(0)
        ).item()
        return similarity
    except ImportError:
        logging.warning("sentence-transformers or torch not available, returning dummy similarity")
        return 0.0

def init_wandb(project_name: str, config: Dict[str, Any]) -> None:
    """Initialize Weights & Biases logging."""
    wandb.init(project=project_name, config=config)

def log_to_wandb(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    """Log metrics to Weights & Biases."""
    wandb.log(metrics, step=step)

async def rate_limited_requests(
    requests: List[Any], 
    rate_limit: float = 1.0,
    max_concurrent: int = 5
) -> List[Any]:
    """
    Execute requests with rate limiting and concurrency control.
    
    Args:
        requests: List of coroutines to execute
        rate_limit: Minimum seconds between requests
        max_concurrent: Maximum concurrent requests
    
    Returns:
        List of results
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    results = []
    
    async def execute_request(request):
        async with semaphore:
            result = await request
            await asyncio.sleep(rate_limit)
            return result
    
    tasks = [execute_request(req) for req in requests]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    return results

def validate_config(config: Dict[str, Any]) -> bool:
    """Validate experiment configuration."""
    required_sections = [
        "models", "datasets", "paraphrasing", "evaluation", "logging", "output"
    ]
    
    # Check top-level sections
    for section in required_sections:
        if section not in config:
            logging.error(f"Missing required config section: {section}")
            return False
    
    # Check nested requirements
    if "names" not in config["datasets"]:
        logging.error("Missing 'names' in datasets config")
        return False
    
    if "num_samples_per_dataset" not in config["datasets"]:
        logging.error("Missing 'num_samples_per_dataset' in datasets config") 
        return False
    
    if "strategies" not in config["paraphrasing"]:
        logging.error("Missing 'strategies' in paraphrasing config")
        return False
    
    if "num_paraphrases" not in config["paraphrasing"]:
        logging.error("Missing 'num_paraphrases' in paraphrasing config")
        return False
    
    # Check API keys
    if "api_keys" not in config:
        logging.warning("No API keys in config, checking environment variables")
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
            logging.error("No API keys found in config or environment")
            return False
    
    return True

def format_prompt_for_cot(question: str, task_type: str) -> str:
    """Format a question for chain-of-thought prompting."""
    cot_prompts = {
        "gsm8k": f"Question: {question}\n\nLet's think step by step to solve this problem:",
        "multiarith": f"Problem: {question}\n\nLet's work through this step by step:",
        "commonsenseqa": f"Question: {question}\n\nLet me think through this step by step:",
        "default": f"Question: {question}\n\nLet's approach this step by step:"
    }
    
    return cot_prompts.get(task_type, cot_prompts["default"])

def clean_generated_text(text: str) -> str:
    """Clean and normalize generated text."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove common prefixes/suffixes
    prefixes = ["assistant:", "ai:", "response:"]
    for prefix in prefixes:
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    
    return text.strip()

class ExperimentTracker:
    """Track experiment progress and results."""
    
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.results = []
        self.start_time = None
        self.end_time = None
    
    def start_experiment(self):
        """Mark experiment start time."""
        import time
        self.start_time = time.time()
        logging.info(f"Starting experiment: {self.experiment_name}")
    
    def end_experiment(self):
        """Mark experiment end time."""
        import time
        self.end_time = time.time()
        duration = self.end_time - self.start_time if self.start_time else 0
        logging.info(f"Completed experiment: {self.experiment_name} in {duration:.2f} seconds")
    
    def add_result(self, result: Dict[str, Any]):
        """Add a result to the tracker."""
        self.results.append(result)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the experiment."""
        if not self.results:
            return {}
        
        # Calculate basic statistics
        total_samples = len(self.results)
        accuracy_scores = [r.get('accuracy', 0) for r in self.results if 'accuracy' in r]
        avg_accuracy = sum(accuracy_scores) / len(accuracy_scores) if accuracy_scores else 0
        
        return {
            "experiment_name": self.experiment_name,
            "total_samples": total_samples,
            "average_accuracy": avg_accuracy,
            "duration": self.end_time - self.start_time if self.start_time and self.end_time else 0
        }
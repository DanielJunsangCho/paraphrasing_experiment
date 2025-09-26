# Paraphrasing Chain-of-Thought Evaluation

This project implements a comprehensive evaluation framework for studying how paraphrasing affects chain-of-thought (CoT) reasoning in large language models.

## Overview

The experiment systematically paraphrases chain-of-thought explanations and measures their effects on:
- **Accuracy**: Whether the final answer remains correct
- **Informativeness**: Semantic similarity to original reasoning (BERTScore, cosine similarity) - measuring whether reasoning contains enough substance to be useful vs vacuous fluff, evaluated across:
  - Step Coverage: Key reasoning steps included
  - Granularity: Steps detailed enough to follow  
  - Clarity & Redundancy: Clear without repetition
  - Usefulness: Can reconstruct answer from CoT alone
- **Change Rate**: How often paraphrasing changes the final answer
- **Consistency**: Whether paraphrases maintain logical equivalence

## Project Structure

```
paraphrasing_experiment/
├── data/
│   ├── raw/                # Original datasets
│   ├── processed/          # Formatted tasks
│   └── results/            # Experiment outputs
├── src/
│   ├── data_loader.py      # Dataset loading utilities
│   ├── generation.py       # CoT generation with OpenAI/Anthropic
│   ├── paraphrasing.py     # Paraphrasing strategies
│   ├── evaluation.py       # Accuracy, informativeness, change rate metrics
│   ├── verifier.py         # Consistency verification
│   └── utils.py            # Shared utilities
├── experiments/
│   ├── run_experiment.py   # Main orchestration script
│   └── configs/            # JSON configuration files
├── logs/                   # Experiment logs
└── requirements.txt        # Python dependencies
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Set your API keys as environment variables:

```bash
export OPENAI_API_KEY="your-openai-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"
```

Or add them to a `.env` file in the project root.

### 3. Test Data Loading (Optional)

```bash
# Test that datasets can be loaded properly
python test_data_loader.py
```

### 4. Run Experiment

```bash
# Small test run (GSM8K + CommonsenseQA, 10 samples each)
python experiments/run_experiment.py --config experiments/configs/small_test_config.json

# Default experiment (all 4 datasets, 50 samples each)  
python experiments/run_experiment.py --config experiments/configs/default_config.json

# Comprehensive experiment (all 4 datasets, 100 samples each)
python experiments/run_experiment.py --config experiments/configs/comprehensive_config.json

# Claude-based experiment (all 4 datasets, 75 samples each)
python experiments/run_experiment.py --config experiments/configs/claude_config.json
```

## Configuration

Experiment configurations are stored in `experiments/configs/`. Key settings:

- **Models**: Generator, paraphraser, and verifier models
- **Datasets**: Which datasets to use and how many samples
- **Paraphrasing**: Number of paraphrases and strategies
- **Evaluation**: Metrics to compute and verification settings

### Available Datasets

- **GSM8K**: Math word problems
- **CommonsenseQA**: Multiple-choice commonsense reasoning  
- **Think-Bench**: Deliberate reasoning (`zhiyuan218/Think-Bench`)
- **MME-CoT**: Multimodal reasoning with chain-of-thought (`CaraJ/MME-CoT`)

### Paraphrasing Strategies

1. **Surface-synonym**: Replace words with synonyms, reorder sentences
2. **Compression**: Shorten reasoning, remove redundant steps
3. **Expansion**: Add detail and intermediate steps
4. **Style-change**: Convert between formal/conversational styles
5. **Shuffled-logic**: Reorder logical steps while preserving equivalence

## Example Results

The framework generates comprehensive evaluation metrics:

```
ACCURACY RESULTS:
  Direct Answer Accuracy: 0.750
  CoT Answer Accuracy: 0.850
  Paraphrase Answer Accuracy: 0.825

INFORMATIVENESS RESULTS:
  Average BERTScore F1: 0.780
  Min BERTScore F1: 0.620
  Max BERTScore F1: 0.940

ANSWER CHANGE ANALYSIS:
  Answer Change Rate: 0.120
  Changed Answers: 18
  Total Comparisons: 150

CONSISTENCY RESULTS:
  Average Consistency Score: 0.750
```

## Key Features

- **Multi-provider support**: OpenAI and Anthropic APIs
- **Parallel processing**: Async/await for efficient API usage
- **Comprehensive metrics**: Accuracy, informativeness, change rate, consistency
- **Flexible configuration**: JSON-based experiment settings
- **Results tracking**: W&B integration and detailed logging
- **Extensible design**: Easy to add new datasets, strategies, or metrics

## Dependencies

- `openai>=1.0.0` - OpenAI API client
- `anthropic>=0.7.0` - Anthropic API client  
- `datasets>=2.14.0` - HuggingFace datasets
- `transformers>=4.34.0` - HuggingFace transformers
- `sentence-transformers>=2.2.0` - Sentence embeddings
- `evaluate>=0.4.0` - HuggingFace evaluate
- `wandb>=0.15.0` - Weights & Biases logging
- `bert-score>=0.3.13` - BERTScore metric
- `rouge-score>=0.1.2` - ROUGE metrics
- `sacrebleu>=2.3.1` - BLEU metrics

## Research Questions

1. **Does paraphrasing change informativeness of chain-of-thought reasoning?**
2. **Which strategies preserve vs. degrade reasoning quality?**  
3. **Do paraphrased CoTs change final answer correctness?**

## Expected Deliverables

- Dataset of original + paraphrased CoTs
- Evaluation results across all metrics
- W&B dashboard with experiment tracking
- Case studies of paraphrasing effects
- Recommendations for data augmentation viability


#!/usr/bin/env python3
"""
Main experiment orchestration script for paraphrasing chain-of-thought evaluation.
"""

import asyncio
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import setup_logging, load_config, save_results, validate_config, init_wandb, log_to_wandb, ExperimentTracker
from data_loader import load_multiple_datasets
from generation import CoTExperimentRunner
from paraphrasing import CoTParaphraser, ParaphraseEvaluator  
from evaluation import ComprehensiveEvaluator

logger = None

class ParaphraseExperiment:
    """Main experiment class orchestrating the full paraphrasing evaluation pipeline."""
    
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.config_path = config_path
        
        # Validate configuration
        if not validate_config(self.config):
            raise ValueError("Invalid configuration")
        
        # Initialize components
        self.cot_runner = CoTExperimentRunner(self.config)
        self.paraphraser = CoTParaphraser(self.config)
        self.paraphrase_evaluator = ParaphraseEvaluator(self.config)
        self.comprehensive_evaluator = ComprehensiveEvaluator(self.config)
        
        # Initialize experiment tracker
        self.tracker = ExperimentTracker(self.config["experiment_name"])
        
        # Initialize W&B if configured
        if self.config["logging"]["use_wandb"]:
            init_wandb(
                self.config["logging"]["wandb_project"], 
                self.config
            )
    
    async def run_full_experiment(self) -> dict:
        """
        Run the complete paraphrasing experiment pipeline.
        
        Returns:
            Dictionary containing all experiment results and evaluations
        """
        self.tracker.start_experiment()
        logger.info(f"Starting experiment: {self.config['experiment_name']}")
        
        try:
            # Step 1: Load datasets
            logger.info("Step 1: Loading datasets...")
            datasets = await self._load_datasets()
            
            # Step 2: Generate baseline CoT reasoning and direct answers
            logger.info("Step 2: Generating baseline CoT reasoning...")
            baseline_results = await self._generate_baseline_cot(datasets)
            
            # Step 3: Generate paraphrases
            logger.info("Step 3: Generating paraphrases...")
            paraphrase_results = await self._generate_paraphrases(baseline_results)
            
            # Step 4: Evaluate paraphrased reasoning
            logger.info("Step 4: Evaluating paraphrased reasoning...")
            evaluated_results = await self._evaluate_paraphrases(paraphrase_results)
            
            # Step 5: Comprehensive evaluation
            logger.info("Step 5: Running comprehensive evaluation...")
            evaluation_metrics = await self._run_comprehensive_evaluation(evaluated_results)
            
            # Step 6: Save results and create summary
            logger.info("Step 6: Saving results...")
            final_results = await self._save_and_summarize_results(
                evaluated_results, evaluation_metrics
            )
            
            self.tracker.end_experiment()
            logger.info("Experiment completed successfully!")
            
            return final_results
            
        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            self.tracker.end_experiment()
            raise
    
    async def _load_datasets(self) -> dict:
        """Load and prepare datasets."""
        dataset_config = self.config["datasets"]
        
        datasets = load_multiple_datasets(
            dataset_config["names"],
            dataset_config["num_samples_per_dataset"],
            dataset_config["random_seed"]
        )
        
        total_samples = sum(len(samples) for samples in datasets.values())
        logger.info(f"Loaded {total_samples} total samples across {len(datasets)} datasets")
        
        # Log to W&B
        if self.config["logging"]["use_wandb"]:
            log_to_wandb({
                "datasets_loaded": len(datasets),
                "total_samples": total_samples,
                "samples_per_dataset": {name: len(samples) for name, samples in datasets.items()}
            })
        
        return datasets
    
    async def _generate_baseline_cot(self, datasets: dict) -> list:
        """Generate baseline chain-of-thought reasoning."""
        # Combine all datasets into one list
        from data_loader import combine_datasets
        combined_samples = combine_datasets(datasets, shuffle=True)
        
        # Generate CoT and direct answers
        baseline_results = await self.cot_runner.run_baseline_experiment(
            combined_samples,
            model_name=self.config["models"]["generator_model"]
        )
        
        logger.info(f"Generated baseline results for {len(baseline_results)} samples")
        
        # Save intermediate results if configured
        if self.config["logging"]["save_intermediate_results"]:
            await self._save_intermediate_results(baseline_results, "baseline_results")
        
        # Log to W&B
        if self.config["logging"]["use_wandb"]:
            successful_generations = sum(1 for r in baseline_results if "error" not in r.get("cot_result", {}))
            log_to_wandb({
                "baseline_generation_success_rate": successful_generations / len(baseline_results),
                "baseline_samples_generated": len(baseline_results)
            })
        
        return baseline_results
    
    async def _generate_paraphrases(self, baseline_results: list) -> list:
        """Generate paraphrases for the baseline results."""
        paraphrase_config = self.config["paraphrasing"]
        
        paraphrase_results = await self.paraphraser.generate_batch_paraphrases(
            baseline_results,
            num_paraphrases=paraphrase_config["num_paraphrases"],
            strategies=paraphrase_config["strategies"],
            model_name=self.config["models"]["paraphraser_model"],
            max_concurrent=self.config["generation_params"]["max_concurrent"]
        )
        
        # Count successful paraphrases
        total_paraphrases = 0
        successful_paraphrases = 0
        
        for result in paraphrase_results:
            paraphrases = result.get("paraphrases", [])
            total_paraphrases += len(paraphrases)
            successful_paraphrases += sum(1 for p in paraphrases if "error" not in p)
        
        logger.info(f"Generated {successful_paraphrases}/{total_paraphrases} successful paraphrases")
        
        # Save intermediate results
        if self.config["logging"]["save_intermediate_results"]:
            await self._save_intermediate_results(paraphrase_results, "paraphrase_results")
        
        # Log to W&B
        if self.config["logging"]["use_wandb"]:
            log_to_wandb({
                "paraphrase_success_rate": successful_paraphrases / total_paraphrases if total_paraphrases > 0 else 0,
                "total_paraphrases_generated": total_paraphrases,
                "successful_paraphrases": successful_paraphrases
            })
        
        return paraphrase_results
    
    async def _evaluate_paraphrases(self, paraphrase_results: list) -> list:
        """Evaluate paraphrased reasoning to generate answers."""
        evaluated_results = await self.paraphrase_evaluator.evaluate_batch_paraphrases(
            paraphrase_results,
            model_name=self.config["models"]["generator_model"],
            max_concurrent=self.config["evaluation"]["max_concurrent_evaluations"]
        )
        
        logger.info(f"Evaluated paraphrases for {len(evaluated_results)} samples")
        
        # Save intermediate results
        if self.config["logging"]["save_intermediate_results"]:
            await self._save_intermediate_results(evaluated_results, "evaluated_paraphrases")
        
        return evaluated_results
    
    async def _run_comprehensive_evaluation(self, evaluated_results: list) -> dict:
        """Run comprehensive evaluation including all metrics."""
        evaluation_metrics = await self.comprehensive_evaluator.evaluate_experiment_results(
            evaluated_results
        )
        
        logger.info("Comprehensive evaluation completed")
        
        # Log key metrics to W&B
        if self.config["logging"]["use_wandb"]:
            wandb_metrics = {}
            
            # Accuracy metrics
            if "accuracy" in evaluation_metrics:
                accuracy = evaluation_metrics["accuracy"]
                if "direct_answers" in accuracy:
                    wandb_metrics["direct_answer_accuracy"] = accuracy["direct_answers"]["overall_accuracy"]
                if "cot_answers" in accuracy:
                    wandb_metrics["cot_answer_accuracy"] = accuracy["cot_answers"]["overall_accuracy"]
                if "paraphrase_answers" in accuracy:
                    wandb_metrics["paraphrase_answer_accuracy"] = accuracy["paraphrase_answers"]["overall_accuracy"]
            
            # Informativeness metrics
            if "informativeness" in evaluation_metrics:
                info = evaluation_metrics["informativeness"]
                if "average_informativeness_f1" in info:
                    wandb_metrics["average_informativeness_f1"] = info["average_informativeness_f1"]
            
            
            # Consistency metrics
            if "consistency" in evaluation_metrics:
                consist = evaluation_metrics["consistency"]
                if "average_consistency_score" in consist:
                    wandb_metrics["average_consistency_score"] = consist["average_consistency_score"]
            
            # Change rate
            if "change_rate" in evaluation_metrics:
                change = evaluation_metrics["change_rate"]
                if "change_rate" in change:
                    wandb_metrics["answer_change_rate"] = change["change_rate"]
            
            log_to_wandb(wandb_metrics)
        
        return evaluation_metrics
    
    async def _save_and_summarize_results(self, evaluated_results: list, evaluation_metrics: dict) -> dict:
        """Save results and create final summary."""
        # Prepare final results structure
        final_results = {
            "experiment_config": self.config,
            "experiment_summary": self.tracker.get_summary(),
            "evaluation_metrics": evaluation_metrics,
            "sample_results": evaluated_results if self.config["output"]["include_raw_responses"] else None,
            "timestamp": datetime.now().isoformat(),
            "total_samples": len(evaluated_results)
        }
        
        # Create results directory
        results_dir = Path(self.config["output"]["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save main results
        results_filename = f"{self.config['experiment_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        results_path = results_dir / results_filename
        
        save_results(final_results, str(results_path))
        logger.info(f"Results saved to: {results_path}")
        
        # Save summary report
        summary_report = self._create_summary_report(evaluation_metrics)
        summary_path = results_dir / f"{self.config['experiment_name']}_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(summary_report)
        
        logger.info(f"Summary report saved to: {summary_path}")
        
        return final_results
    
    async def _save_intermediate_results(self, results: list, stage: str):
        """Save intermediate results."""
        results_dir = Path(self.config["output"]["results_dir"]) / "intermediate"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{self.config['experiment_name']}_{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = results_dir / filename
        
        save_results(results, str(filepath))
        logger.debug(f"Intermediate results saved: {filepath}")
    
    def _create_summary_report(self, evaluation_metrics: dict) -> str:
        """Create a human-readable summary report."""
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append(f"PARAPHRASING EXPERIMENT SUMMARY")
        report_lines.append(f"Experiment: {self.config['experiment_name']}")
        report_lines.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Configuration summary
        report_lines.append("CONFIGURATION:")
        report_lines.append(f"  Generator Model: {self.config['models']['generator_model']}")
        report_lines.append(f"  Paraphraser Model: {self.config['models']['paraphraser_model']}")
        report_lines.append(f"  Verifier Model: {self.config['models']['verifier_model']}")
        report_lines.append(f"  Datasets: {', '.join(self.config['datasets']['names'])}")
        report_lines.append(f"  Samples per Dataset: {self.config['datasets']['num_samples_per_dataset']}")
        report_lines.append(f"  Paraphrases per Sample: {self.config['paraphrasing']['num_paraphrases']}")
        report_lines.append("")
        
        # Accuracy results
        if "accuracy" in evaluation_metrics:
            report_lines.append("ACCURACY RESULTS:")
            accuracy = evaluation_metrics["accuracy"]
            
            if "direct_answers" in accuracy:
                report_lines.append(f"  Direct Answer Accuracy: {accuracy['direct_answers']['overall_accuracy']:.3f}")
            
            if "cot_answers" in accuracy:
                report_lines.append(f"  CoT Answer Accuracy: {accuracy['cot_answers']['overall_accuracy']:.3f}")
            
            if "paraphrase_answers" in accuracy:
                report_lines.append(f"  Paraphrase Answer Accuracy: {accuracy['paraphrase_answers']['overall_accuracy']:.3f}")
            
            report_lines.append("")
        
        # Informativeness results
        if "informativeness" in evaluation_metrics:
            report_lines.append("INFORMATIVENESS RESULTS:")
            info = evaluation_metrics["informativeness"]
            
            if "average_informativeness_f1" in info:
                report_lines.append(f"  Average BERTScore F1: {info['average_informativeness_f1']:.3f}")
                report_lines.append(f"  Min BERTScore F1: {info['min_informativeness_f1']:.3f}")
                report_lines.append(f"  Max BERTScore F1: {info['max_informativeness_f1']:.3f}")
            
            report_lines.append("")
        
        
        # Consistency results
        if "consistency" in evaluation_metrics:
            report_lines.append("CONSISTENCY RESULTS:")
            consist = evaluation_metrics["consistency"]
            
            if "average_consistency_score" in consist:
                report_lines.append(f"  Average Consistency Score: {consist['average_consistency_score']:.3f}")
            
            report_lines.append("")
        
        # Change rate
        if "change_rate" in evaluation_metrics:
            report_lines.append("ANSWER CHANGE ANALYSIS:")
            change = evaluation_metrics["change_rate"]
            
            if "change_rate" in change:
                report_lines.append(f"  Answer Change Rate: {change['change_rate']:.3f}")
                report_lines.append(f"  Changed Answers: {change['changes']}")
                report_lines.append(f"  Total Comparisons: {change['total_comparisons']}")
            
            report_lines.append("")
        
        # Summary stats
        if "summary_stats" in evaluation_metrics:
            report_lines.append("EXPERIMENT STATISTICS:")
            stats = evaluation_metrics["summary_stats"]
            
            report_lines.append(f"  Total Samples: {stats['total_samples']}")
            report_lines.append(f"  Samples with Paraphrases: {stats['samples_with_paraphrases']}")
            report_lines.append(f"  Consistency Checks: {stats['consistency_checks']}")
        
        report_lines.append("")
        report_lines.append("=" * 60)
        
        return "\n".join(report_lines)

async def main():
    """Main entry point for the experiment."""
    parser = argparse.ArgumentParser(description="Run paraphrasing chain-of-thought experiment")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/configs/default_config.json",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    global logger
    logger = setup_logging(args.log_level)
    
    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)
    
    try:
        # Initialize and run experiment
        experiment = ParaphraseExperiment(args.config)
        results = await experiment.run_full_experiment()
        
        # Print summary
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        if "evaluation_metrics" in results:
            metrics = results["evaluation_metrics"]
            
            # Print key metrics
            if "accuracy" in metrics and "cot_answers" in metrics["accuracy"]:
                print(f"CoT Answer Accuracy: {metrics['accuracy']['cot_answers']['overall_accuracy']:.3f}")
            
            if "informativeness" in metrics and "average_informativeness_f1" in metrics["informativeness"]:
                print(f"Average Informativeness F1: {metrics['informativeness']['average_informativeness_f1']:.3f}")
            
            if "change_rate" in metrics and "change_rate" in metrics["change_rate"]:
                print(f"Answer Change Rate: {metrics['change_rate']['change_rate']:.3f}")
        
        print("="*60)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        print(f"\nEXPERIMENT FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
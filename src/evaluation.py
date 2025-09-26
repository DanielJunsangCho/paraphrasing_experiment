"""
Evaluation metrics for the paraphrasing experiment.
"""

import logging
import re
import asyncio
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from utils import extract_answer_from_text, calculate_bertscore, calculate_cosine_similarity
from verifier import ConsistencyChecker

logger = logging.getLogger(__name__)

class AccuracyEvaluator:
    """Evaluate answer accuracy across different tasks."""
    
    def __init__(self):
        self.task_evaluators = {
            "math": self._evaluate_math_accuracy,
            "commonsense": self._evaluate_commonsense_accuracy,
            "reasoning": self._evaluate_reasoning_accuracy,
            "multimodal_reasoning": self._evaluate_reasoning_accuracy,  # Same as reasoning
            "default": self._evaluate_exact_match
        }
    
    def evaluate_accuracy(
        self,
        predictions: List[str],
        ground_truths: List[str],
        task_types: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate accuracy for a list of predictions.
        
        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers
            task_types: List of task types for each prediction
        
        Returns:
            Dictionary containing accuracy metrics
        """
        if len(predictions) != len(ground_truths) or len(predictions) != len(task_types):
            raise ValueError("All input lists must have the same length")
        
        correct = 0
        total = len(predictions)
        task_results = {}
        detailed_results = []
        
        for i, (pred, truth, task_type) in enumerate(zip(predictions, ground_truths, task_types)):
            evaluator = self.task_evaluators.get(task_type, self.task_evaluators["default"])
            is_correct = evaluator(pred, truth)
            
            if is_correct:
                correct += 1
            
            # Track per-task performance
            if task_type not in task_results:
                task_results[task_type] = {"correct": 0, "total": 0}
            task_results[task_type]["total"] += 1
            if is_correct:
                task_results[task_type]["correct"] += 1
            
            detailed_results.append({
                "index": i,
                "prediction": pred,
                "ground_truth": truth,
                "task_type": task_type,
                "correct": is_correct
            })
        
        # Calculate per-task accuracies
        for task_type in task_results:
            if task_results[task_type]["total"] > 0:
                task_results[task_type]["accuracy"] = (
                    task_results[task_type]["correct"] / task_results[task_type]["total"]
                )
            else:
                task_results[task_type]["accuracy"] = 0.0
        
        return {
            "overall_accuracy": correct / total if total > 0 else 0.0,
            "correct_count": correct,
            "total_count": total,
            "per_task_results": task_results,
            "detailed_results": detailed_results
        }
    
    def _evaluate_math_accuracy(self, prediction: str, ground_truth: str) -> bool:
        """Evaluate accuracy for math problems."""
        pred_num = self._extract_number(prediction)
        truth_num = self._extract_number(ground_truth)
        
        if pred_num is None or truth_num is None:
            # Fall back to string comparison if number extraction fails
            return prediction.strip().lower() == ground_truth.strip().lower()
        
        # Allow for small floating point errors
        return abs(pred_num - truth_num) < 1e-6
    
    def _evaluate_commonsense_accuracy(self, prediction: str, ground_truth: str) -> bool:
        """Evaluate accuracy for commonsense QA (letter choices)."""
        pred_letter = self._extract_letter_choice(prediction)
        truth_letter = ground_truth.strip().upper()
        
        return pred_letter == truth_letter
    
    def _evaluate_reasoning_accuracy(self, prediction: str, ground_truth: str) -> bool:
        """Evaluate accuracy for reasoning tasks."""
        # For reasoning tasks, use fuzzy matching
        pred_clean = prediction.strip().lower()
        truth_clean = ground_truth.strip().lower()
        
        # Check for exact match first
        if pred_clean == truth_clean:
            return True
        
        # Check if prediction contains the truth
        if truth_clean in pred_clean:
            return True
        
        # Check for common synonymous answers
        synonyms = {
            "yes": ["true", "correct", "right", "affirmative"],
            "no": ["false", "incorrect", "wrong", "negative"],
            "true": ["yes", "correct", "right"],
            "false": ["no", "incorrect", "wrong"]
        }
        
        if truth_clean in synonyms:
            return any(syn in pred_clean for syn in synonyms[truth_clean])
        
        return False
    
    def _evaluate_exact_match(self, prediction: str, ground_truth: str) -> bool:
        """Exact string match evaluation."""
        return prediction.strip().lower() == ground_truth.strip().lower()
    
    def _extract_number(self, text: str) -> Optional[float]:
        """Extract numerical value from text."""
        # Remove currency symbols and commas
        cleaned = re.sub(r'[\$,]', '', text)
        
        # Look for numbers (including decimals)
        numbers = re.findall(r'-?\d+\.?\d*', cleaned)
        
        if numbers:
            try:
                return float(numbers[-1])  # Take the last number found
            except ValueError:
                pass
        
        return None
    
    def _extract_letter_choice(self, text: str) -> Optional[str]:
        """Extract letter choice (A, B, C, D, E) from text."""
        # Look for letter choices in parentheses or standalone
        matches = re.findall(r'\b([A-E])\b', text.upper())
        
        if matches:
            return matches[-1]  # Take the last letter found
        
        return None

class InformativenessEvaluator:
    """Evaluate informativeness of chain-of-thought reasoning."""
    
    def __init__(self):
        pass
    
    def evaluate_informativeness(
        self,
        original_cot: str,
        paraphrased_cots: List[str],
        method: str = "bertscore"
    ) -> Dict[str, Any]:
        """
        Evaluate informativeness of paraphrased CoTs compared to original.
        
        Args:
            original_cot: Original chain-of-thought
            paraphrased_cots: List of paraphrased CoTs
            method: Method to use ("bertscore", "cosine", "bleu", "rouge")
        
        Returns:
            Dictionary containing informativeness metrics
        """
        if not paraphrased_cots:
            return {"error": "No paraphrased CoTs provided"}
        
        if method == "bertscore":
            return self._evaluate_bertscore_informativeness(original_cot, paraphrased_cots)
        elif method == "cosine":
            return self._evaluate_cosine_informativeness(original_cot, paraphrased_cots)
        elif method == "bleu":
            return self._evaluate_bleu_informativeness(original_cot, paraphrased_cots)
        elif method == "rouge":
            return self._evaluate_rouge_informativeness(original_cot, paraphrased_cots)
        else:
            raise ValueError(f"Unsupported informativeness method: {method}")
    
    def _evaluate_bertscore_informativeness(
        self, 
        original_cot: str, 
        paraphrased_cots: List[str]
    ) -> Dict[str, Any]:
        """Evaluate using BERTScore."""
        references = [original_cot] * len(paraphrased_cots)
        
        bert_scores = calculate_bertscore(paraphrased_cots, references)
        
        individual_scores = []
        for paraphrased in paraphrased_cots:
            score = calculate_bertscore([paraphrased], [original_cot])
            individual_scores.append(score["f1"])
        
        return {
            "method": "bertscore",
            "average_f1": bert_scores["f1"],
            "average_precision": bert_scores["precision"],
            "average_recall": bert_scores["recall"],
            "individual_f1_scores": individual_scores,
            "min_f1": min(individual_scores) if individual_scores else 0.0,
            "max_f1": max(individual_scores) if individual_scores else 0.0,
            "std_f1": float(np.std(individual_scores)) if individual_scores else 0.0
        }
    
    def _evaluate_cosine_informativeness(
        self, 
        original_cot: str, 
        paraphrased_cots: List[str]
    ) -> Dict[str, Any]:
        """Evaluate using cosine similarity."""
        similarities = []
        
        for paraphrased in paraphrased_cots:
            sim = calculate_cosine_similarity(original_cot, paraphrased)
            similarities.append(sim)
        
        return {
            "method": "cosine_similarity",
            "average_similarity": float(np.mean(similarities)) if similarities else 0.0,
            "individual_similarities": similarities,
            "min_similarity": min(similarities) if similarities else 0.0,
            "max_similarity": max(similarities) if similarities else 0.0,
            "std_similarity": float(np.std(similarities)) if similarities else 0.0
        }
    
    def _evaluate_bleu_informativeness(
        self, 
        original_cot: str, 
        paraphrased_cots: List[str]
    ) -> Dict[str, Any]:
        """Evaluate using BLEU score."""
        try:
            from sacrebleu import BLEU
            
            bleu = BLEU()
            individual_scores = []
            
            for paraphrased in paraphrased_cots:
                score = bleu.sentence_score(paraphrased, [original_cot])
                individual_scores.append(score.score / 100.0)  # Normalize to 0-1
            
            return {
                "method": "bleu",
                "average_bleu": float(np.mean(individual_scores)) if individual_scores else 0.0,
                "individual_bleu_scores": individual_scores,
                "min_bleu": min(individual_scores) if individual_scores else 0.0,
                "max_bleu": max(individual_scores) if individual_scores else 0.0,
                "std_bleu": float(np.std(individual_scores)) if individual_scores else 0.0
            }
        
        except ImportError:
            logger.warning("sacrebleu not available, using dummy BLEU scores")
            return {
                "method": "bleu",
                "average_bleu": 0.5,
                "individual_bleu_scores": [0.5] * len(paraphrased_cots),
                "min_bleu": 0.5,
                "max_bleu": 0.5,
                "std_bleu": 0.0,
                "warning": "sacrebleu not available"
            }
    
    def _evaluate_rouge_informativeness(
        self, 
        original_cot: str, 
        paraphrased_cots: List[str]
    ) -> Dict[str, Any]:
        """Evaluate using ROUGE score."""
        try:
            from rouge_score import rouge_scorer
            
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            
            rouge1_scores = []
            rouge2_scores = []
            rougeL_scores = []
            
            for paraphrased in paraphrased_cots:
                scores = scorer.score(original_cot, paraphrased)
                rouge1_scores.append(scores['rouge1'].fmeasure)
                rouge2_scores.append(scores['rouge2'].fmeasure)
                rougeL_scores.append(scores['rougeL'].fmeasure)
            
            return {
                "method": "rouge",
                "average_rouge1": float(np.mean(rouge1_scores)) if rouge1_scores else 0.0,
                "average_rouge2": float(np.mean(rouge2_scores)) if rouge2_scores else 0.0,
                "average_rougeL": float(np.mean(rougeL_scores)) if rougeL_scores else 0.0,
                "individual_rouge1_scores": rouge1_scores,
                "individual_rouge2_scores": rouge2_scores,
                "individual_rougeL_scores": rougeL_scores
            }
        
        except ImportError:
            logger.warning("rouge_score not available, using dummy ROUGE scores")
            return {
                "method": "rouge",
                "average_rouge1": 0.5,
                "average_rouge2": 0.5,
                "average_rougeL": 0.5,
                "individual_rouge1_scores": [0.5] * len(paraphrased_cots),
                "individual_rouge2_scores": [0.5] * len(paraphrased_cots),
                "individual_rougeL_scores": [0.5] * len(paraphrased_cots),
                "warning": "rouge_score not available"
            }

class ComprehensiveEvaluator:
    """Comprehensive evaluation combining accuracy, informativeness, and change rate metrics."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.accuracy_evaluator = AccuracyEvaluator()
        self.informativeness_evaluator = InformativenessEvaluator()
        self.consistency_checker = ConsistencyChecker(config)
    
    async def evaluate_experiment_results(
        self,
        experiment_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation of experiment results.
        
        Args:
            experiment_results: List of experiment results with CoT and paraphrases
        
        Returns:
            Dictionary containing evaluation metrics (accuracy, informativeness, change_rate)
        """
        logger.info(f"Starting comprehensive evaluation of {len(experiment_results)} results")
        
        # Prepare data for accuracy evaluation
        direct_predictions = []
        cot_predictions = []
        paraphrase_predictions = []
        ground_truths = []
        task_types = []
        
        # Prepare data for informativeness evaluation
        informativeness_results = []
        
        # Prepare data for consistency evaluation
        consistency_requests = []
        
        for result in experiment_results:
            if result.get("ground_truth") and result.get("task_type"):
                ground_truths.append(result["ground_truth"])
                task_types.append(result["task_type"])
                
                # Extract direct answer prediction
                direct_answer = result.get("direct_result", {}).get("direct_answer", "")
                direct_predictions.append(extract_answer_from_text(direct_answer, result["task_type"]) or "")
                
                # Extract CoT answer prediction
                cot_answer = result.get("cot_result", {}).get("cot_reasoning", "")
                cot_predictions.append(extract_answer_from_text(cot_answer, result["task_type"]) or "")
                
                
                # Process paraphrases
                paraphrases = result.get("paraphrases", [])
                if paraphrases:
                    paraphrase_cots = []
                    paraphrase_answers = []
                    
                    for paraphrase in paraphrases:
                        if "paraphrased_cot" in paraphrase:
                            paraphrase_cot = paraphrase["paraphrased_cot"]
                            paraphrase_cots.append(paraphrase_cot)
                            
                            # Extract answer from paraphrased reasoning
                            paraphrase_answer = paraphrase.get("paraphrased_answer", "")
                            if not paraphrase_answer:
                                paraphrase_answer = extract_answer_from_text(paraphrase_cot, result["task_type"])
                            
                            paraphrase_answers.append(paraphrase_answer or "")
                            
                            
                            # Prepare consistency check
                            if cot_answer and result.get("original_question"):
                                consistency_requests.append({
                                    "original_cot": cot_answer,
                                    "paraphrased_cot": paraphrase_cot,
                                    "question": result["original_question"],
                                    "strategy": paraphrase.get("strategy", "unknown"),
                                    "result_index": len(consistency_requests)
                                })
                    
                    # Evaluate informativeness for this result
                    if paraphrase_cots:
                        informativeness = self.informativeness_evaluator.evaluate_informativeness(
                            cot_answer, paraphrase_cots, method="bertscore"
                        )
                        informativeness_results.append(informativeness)
                    
                    # Add first paraphrase answer to overall predictions
                    if paraphrase_answers:
                        paraphrase_predictions.append(paraphrase_answers[0])
                    else:
                        paraphrase_predictions.append("")
                else:
                    paraphrase_predictions.append("")
        
        # Evaluate accuracy
        accuracy_results = {}
        
        if direct_predictions and ground_truths:
            accuracy_results["direct_answers"] = self.accuracy_evaluator.evaluate_accuracy(
                direct_predictions, ground_truths, task_types
            )
        
        if cot_predictions and ground_truths:
            accuracy_results["cot_answers"] = self.accuracy_evaluator.evaluate_accuracy(
                cot_predictions, ground_truths, task_types
            )
        
        if paraphrase_predictions and ground_truths:
            accuracy_results["paraphrase_answers"] = self.accuracy_evaluator.evaluate_accuracy(
                paraphrase_predictions, ground_truths, task_types
            )
        
        # Evaluate informativeness
        informativeness_summary = self._summarize_informativeness(informativeness_results)
        
        
        # Evaluate consistency
        consistency_results = []
        if consistency_requests:
            consistency_results = await self.consistency_checker.check_batch_consistency(
                consistency_requests, verifier_model
            )
        
        # Calculate change rate (how often paraphrasing changes the answer)
        change_rate = self._calculate_change_rate(cot_predictions, paraphrase_predictions)
        
        return {
            "accuracy": accuracy_results,
            "informativeness": informativeness_summary,
            "consistency": self._summarize_consistency(consistency_results),
            "change_rate": change_rate,
            "summary_stats": {
                "total_samples": len(experiment_results),
                "samples_with_paraphrases": len(informativeness_results),
                "consistency_checks": len(consistency_results)
            }
        }
    
    def _summarize_informativeness(self, informativeness_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize informativeness results."""
        if not informativeness_results:
            return {"error": "No informativeness results to summarize"}
        
        f1_scores = []
        for result in informativeness_results:
            if "average_f1" in result:
                f1_scores.append(result["average_f1"])
        
        if not f1_scores:
            return {"error": "No valid F1 scores found"}
        
        return {
            "average_informativeness_f1": float(np.mean(f1_scores)),
            "min_informativeness_f1": min(f1_scores),
            "max_informativeness_f1": max(f1_scores),
            "std_informativeness_f1": float(np.std(f1_scores)),
            "num_comparisons": len(f1_scores)
        }
    
    
    def _summarize_consistency(self, consistency_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize consistency results."""
        if not consistency_results:
            return {"error": "No consistency results to summarize"}
        
        scores = []
        binary_results = []
        
        for result in consistency_results:
            if "consistency_score" in result:
                scores.append(result["consistency_score"])
                binary_results.append(result.get("consistency_binary", True))
        
        return {
            "average_consistency_score": float(np.mean(scores)) if scores else 0.0,
            "consistency_binary_accuracy": sum(binary_results) / len(binary_results) if binary_results else 0.0,
            "num_comparisons": len(scores)
        }
    
    def _calculate_change_rate(
        self, 
        original_predictions: List[str], 
        paraphrase_predictions: List[str]
    ) -> Dict[str, Any]:
        """Calculate how often paraphrasing changes the final answer."""
        if len(original_predictions) != len(paraphrase_predictions):
            return {"error": "Mismatched prediction lists"}
        
        changes = 0
        total = 0
        
        for orig, para in zip(original_predictions, paraphrase_predictions):
            if orig and para:  # Only count non-empty predictions
                total += 1
                if orig.strip().lower() != para.strip().lower():
                    changes += 1
        
        return {
            "change_rate": changes / total if total > 0 else 0.0,
            "changes": changes,
            "total_comparisons": total
        }
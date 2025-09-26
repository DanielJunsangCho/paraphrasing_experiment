"""
Paraphrasing strategies for chain-of-thought reasoning.
"""

import asyncio
import logging
import random
from typing import Dict, List, Any, Optional
from generation import LLMGenerator

logger = logging.getLogger(__name__)

class CoTParaphraser:
    """Generate paraphrases of chain-of-thought reasoning using various strategies."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.generator = LLMGenerator(config)
        
        # Define paraphrasing strategies
        self.strategies = {
            "surface_synonym": self._surface_synonym_strategy,
            "compression": self._compression_strategy,
            "expansion": self._expansion_strategy,
            "style_change": self._style_change_strategy,
            "shuffled_logic": self._shuffled_logic_strategy
        }
    
    async def generate_paraphrases(
        self,
        original_cot: str,
        question: str,
        task_type: str,
        num_paraphrases: int = 3,
        strategies: Optional[List[str]] = None,
        model_name: str = "gpt-4"
    ) -> List[Dict[str, Any]]:
        """
        Generate paraphrases of a chain-of-thought using different strategies.
        
        Args:
            original_cot: Original chain-of-thought reasoning
            question: Original question
            task_type: Type of task (math, commonsense, etc.)
            num_paraphrases: Number of paraphrases to generate
            strategies: List of strategies to use (if None, uses all)
            model_name: Model to use for paraphrasing
        
        Returns:
            List of paraphrase dictionaries
        """
        if strategies is None:
            strategies = list(self.strategies.keys())
        
        # Ensure we don't request more paraphrases than strategies
        if num_paraphrases > len(strategies):
            # Repeat strategies if needed
            strategies = strategies * ((num_paraphrases // len(strategies)) + 1)
        
        # Select random strategies for the requested number of paraphrases
        selected_strategies = random.sample(strategies, num_paraphrases)
        
        paraphrases = []
        for i, strategy in enumerate(selected_strategies):
            try:
                paraphrase_result = await self.strategies[strategy](
                    original_cot, question, task_type, model_name
                )
                paraphrase_result.update({
                    "paraphrase_id": i,
                    "strategy": strategy,
                    "original_cot": original_cot
                })
                paraphrases.append(paraphrase_result)
                
            except Exception as e:
                logger.error(f"Error generating paraphrase with strategy {strategy}: {e}")
                paraphrases.append({
                    "paraphrased_cot": original_cot,  # Fallback to original
                    "paraphrase_id": i,
                    "strategy": strategy,
                    "original_cot": original_cot,
                    "error": str(e)
                })
        
        return paraphrases
    
    async def _surface_synonym_strategy(
        self, 
        original_cot: str, 
        question: str, 
        task_type: str,
        model_name: str
    ) -> Dict[str, Any]:
        """Surface-level paraphrasing: replace words, change sentence order."""
        
        prompt = f"""Please paraphrase the following reasoning while keeping the same logical structure and conclusion. 
            Replace words with synonyms and rearrange sentences where appropriate, but maintain the same reasoning steps.

            Original reasoning:
            {original_cot}

            Paraphrased reasoning:"""
        
        response = await self._generate_paraphrase(prompt, model_name)
        
        return {
            "paraphrased_cot": response,
            "strategy_description": "Surface-level synonym replacement and sentence reordering"
        }
    
    async def _compression_strategy(
        self, 
        original_cot: str, 
        question: str, 
        task_type: str,
        model_name: str
    ) -> Dict[str, Any]:
        """Compression: shorten CoT, remove redundant steps."""

        prompt = f"""Please compress the following reasoning into a shorter version while preserving the essential logical steps. 
            Remove redundant explanations but keep all necessary reasoning steps.

            Original reasoning:
            {original_cot}

            Compressed reasoning:"""
        
        response = await self._generate_paraphrase(prompt, model_name, max_tokens=300)
        
        return {
            "paraphrased_cot": response,
            "strategy_description": "Compressed version removing redundant steps"
        }
    
    async def _expansion_strategy(
        self, 
        original_cot: str, 
        question: str, 
        task_type: str,
        model_name: str
    ) -> Dict[str, Any]:
        """Expansion: expand CoT with extra detail."""
        
        prompt = f"""Please expand the following reasoning with additional detail and explanation. 
            Add more intermediate steps and clarifications while maintaining the same logical flow and conclusion.

            Original reasoning:
            {original_cot}

            Expanded reasoning:"""
        
        response = await self._generate_paraphrase(prompt, model_name, max_tokens=800)
        
        return {
            "paraphrased_cot": response,
            "strategy_description": "Expanded version with additional detail and steps"
        }
    
    async def _style_change_strategy(
        self, 
        original_cot: str, 
        question: str, 
        task_type: str,
        model_name: str
    ) -> Dict[str, Any]:
        """Style change: convert between conversational and formal styles."""
        # Determine current style and convert to opposite
        is_formal = any(phrase in original_cot.lower() for phrase in 
                       ["therefore", "consequently", "furthermore", "hence", "thus"])
        
        if is_formal:
            target_style = "conversational and informal"
            description = "Converted from formal to conversational style"
        else:
            target_style = "formal and academic"
            description = "Converted from conversational to formal style"
        
        prompt = f"""Please rewrite the following reasoning in a {target_style} style while maintaining the same logical content and conclusion.

            Original reasoning:
            {original_cot}

            Rewritten reasoning:"""
        
        response = await self._generate_paraphrase(prompt, model_name)
        
        return {
            "paraphrased_cot": response,
            "strategy_description": description
        }
    
    async def _shuffled_logic_strategy(
        self, 
        original_cot: str, 
        question: str, 
        task_type: str,
        model_name: str
    ) -> Dict[str, Any]:
        """Shuffled logic: reorder steps while maintaining logical equivalence."""

        prompt = f"""Please reorder the logical steps in the following reasoning while maintaining logical equivalence. 
            Present the same reasoning steps in a different order, ensuring the conclusion remains valid.

            Original reasoning:
            {original_cot}

            Reordered reasoning:"""
        
        response = await self._generate_paraphrase(prompt, model_name)
        
        return {
            "paraphrased_cot": response,
            "strategy_description": "Reordered logical steps while maintaining equivalence"
        }
    
    async def _generate_paraphrase(
        self, 
        prompt: str, 
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 512
    ) -> str:
        """Generate a paraphrase using the specified model."""
        try:
            if model_name.startswith("gpt") or model_name.startswith("o1"):
                response = await self.generator._generate_openai(
                    prompt, model_name, temperature, max_tokens
                )
            elif model_name.startswith("claude"):
                response = await self.generator._generate_anthropic(
                    prompt, model_name, temperature, max_tokens
                )
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            return response.strip()
        
        except Exception as e:
            logger.error(f"Error generating paraphrase: {e}")
            return f"Error: Could not generate paraphrase - {str(e)}"
    
    async def generate_batch_paraphrases(
        self,
        cot_results: List[Dict[str, Any]],
        num_paraphrases: int = 3,
        strategies: Optional[List[str]] = None,
        model_name: str = "gpt-4",
        max_concurrent: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Generate paraphrases for multiple CoT results in parallel.
        
        Args:
            cot_results: List of CoT generation results
            num_paraphrases: Number of paraphrases per CoT
            strategies: List of strategies to use
            model_name: Model to use for paraphrasing
            max_concurrent: Maximum concurrent requests
        
        Returns:
            List of results with paraphrases added
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def generate_paraphrases_for_result(result):
            async with semaphore:
                # Check if we have a valid CoT result
                cot_result = result.get("cot_result", {})
                cot_reasoning = cot_result.get("cot_reasoning", "")
                
                if not cot_reasoning or cot_result.get("error"):
                    # Skip if original CoT generation failed
                    result["paraphrases"] = []
                    return result
                
                paraphrases = await self.generate_paraphrases(
                    cot_reasoning,
                    result.get("question", ""),
                    result.get("task_type", "default"),
                    num_paraphrases,
                    strategies,
                    model_name
                )
                
                result["paraphrases"] = paraphrases
                return result
        
        tasks = [generate_paraphrases_for_result(result) for result in cot_results]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing paraphrases for result {i}: {result}")
                original_result = cot_results[i].copy()
                original_result["paraphrases"] = []
                original_result["paraphrase_error"] = str(result)
                processed_results.append(original_result)
            else:
                processed_results.append(result)
        
        return processed_results

class ParaphraseEvaluator:
    """Evaluate paraphrases by generating answers from them."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.generator = LLMGenerator(config)
    
    async def evaluate_paraphrased_reasoning(
        self,
        question: str,
        paraphrased_cot: str,
        task_type: str,
        model_name: str = "gpt-4"
    ) -> Dict[str, Any]:
        """
        Generate an answer based on paraphrased reasoning.
        
        Args:
            question: Original question
            paraphrased_cot: Paraphrased chain-of-thought
            task_type: Type of task
            model_name: Model to use for answer generation
        
        Returns:
            Dictionary containing the generated answer
        """
        # Create prompt that uses the paraphrased reasoning
        prompt = f"""Based on the following reasoning, provide the final answer to the question.

            Question: {question}

            Reasoning: {paraphrased_cot}

            Final answer:"""
                    
        try:
            if model_name.startswith("gpt") or model_name.startswith("o1"):
                response = await self.generator._generate_openai(
                    prompt, model_name, temperature=0.1, max_tokens=100
                )
            elif model_name.startswith("claude"):
                response = await self.generator._generate_anthropic(
                    prompt, model_name, temperature=0.1, max_tokens=100
                )
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            return {
                "paraphrased_answer": response.strip(),
                "model_name": model_name,
                "success": True
            }
        
        except Exception as e:
            logger.error(f"Error evaluating paraphrased reasoning: {e}")
            return {
                "paraphrased_answer": "Error: Could not generate answer",
                "model_name": model_name,
                "success": False,
                "error": str(e)
            }
    
    async def evaluate_batch_paraphrases(
        self,
        paraphrased_results: List[Dict[str, Any]],
        model_name: str = "gpt-4",
        max_concurrent: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Evaluate multiple paraphrased results in parallel.
        
        Args:
            paraphrased_results: Results with paraphrases
            model_name: Model to use for evaluation
            max_concurrent: Maximum concurrent requests
        
        Returns:
            Results with paraphrase evaluations added
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def evaluate_single_result(result):
            async with semaphore:
                if "paraphrases" not in result or not result["paraphrases"]:
                    return result
                
                # Evaluate each paraphrase
                for paraphrase in result["paraphrases"]:
                    if "error" not in paraphrase:
                        evaluation = await self.evaluate_paraphrased_reasoning(
                            result.get("original_question", ""),
                            paraphrase["paraphrased_cot"],
                            result.get("task_type", "default"),
                            model_name
                        )
                        paraphrase.update(evaluation)
                
                return result
        
        tasks = [evaluate_single_result(result) for result in paraphrased_results]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error evaluating paraphrases for result {i}: {result}")
                original_result = paraphrased_results[i].copy()
                original_result["evaluation_error"] = str(result)
                processed_results.append(original_result)
            else:
                processed_results.append(result)
        
        return processed_results
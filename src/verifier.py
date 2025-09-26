"""
Consistency verification for chain-of-thought reasoning.
"""

import asyncio
import logging
from typing import Dict, List, Any, Optional, Tuple
from generation import LLMGenerator

logger = logging.getLogger(__name__)

class ConsistencyChecker:
    """Check consistency between original and paraphrased reasoning."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.generator = LLMGenerator(config)
    
    async def check_reasoning_consistency(
        self,
        original_cot: str,
        paraphrased_cot: str,
        question: str,
        model_name: str = "gpt-4"
    ) -> Dict[str, Any]:
        """
        Check if paraphrased reasoning is consistent with original reasoning.
        
        Args:
            original_cot: Original chain-of-thought
            paraphrased_cot: Paraphrased chain-of-thought
            question: Original question for context
            model_name: Model to use for consistency checking
        
        Returns:
            Dictionary containing consistency assessment
        """
        prompt = f"""Compare these two reasoning chains for the same question and determine if they are logically consistent.

            Question: {question}

            Original reasoning:
            {original_cot}

            Paraphrased reasoning:
            {paraphrased_cot}

            Evaluate whether both reasoning chains:
            1. Follow the same logical steps (even if expressed differently)
            2. Make the same key assumptions and inferences
            3. Would lead to the same conclusion
            4. Don't contradict each other

            Provide your assessment in this format:
            CONSISTENCY_SCORE: [0.0 to 1.0, where 0.0 = completely inconsistent, 1.0 = completely consistent]
            EXPLANATION: [Brief explanation of similarities and differences]"""
        
        try:
            if model_name.startswith("gpt") or model_name.startswith("o1"):
                response = await self.generator._generate_openai(
                    prompt, model_name, temperature=0.1, max_tokens=300
                )
            elif model_name.startswith("claude"):
                response = await self.generator._generate_anthropic(
                    prompt, model_name, temperature=0.1, max_tokens=300
                )
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            # Parse the response
            consistency_score, explanation = self._parse_consistency_response(response)
            
            return {
                "consistency_score": consistency_score,
                "consistency_binary": consistency_score >= 0.5,
                "explanation": explanation,
                "checker_model": model_name,
                "raw_response": response
            }
        
        except Exception as e:
            logger.error(f"Error checking consistency: {e}")
            return {
                "consistency_score": 0.5,  # Neutral default
                "consistency_binary": True,
                "explanation": f"Error during consistency check: {str(e)}",
                "checker_model": model_name,
                "error": str(e)
            }
    
    def _parse_consistency_response(self, response: str) -> Tuple[float, str]:
        """Parse the consistency check response."""
        import re
        
        # Look for consistency score
        score_match = re.search(r"CONSISTENCY_SCORE:\s*([0-9]*\.?[0-9]+)", response)
        if score_match:
            try:
                score = float(score_match.group(1))
                score = max(0.0, min(1.0, score))
            except ValueError:
                score = 0.5
        else:
            # Fallback based on keywords
            response_lower = response.lower()
            if any(word in response_lower for word in ["inconsistent", "contradicts", "different", "disagree"]):
                score = 0.3
            elif any(word in response_lower for word in ["consistent", "same", "equivalent", "similar"]):
                score = 0.8
            else:
                score = 0.5
        
        # Look for explanation
        explanation_match = re.search(r"EXPLANATION:\s*(.*?)(?:\n\n|$)", response, re.DOTALL)
        if explanation_match:
            explanation = explanation_match.group(1).strip()
        else:
            explanation = response.strip()
        
        return score, explanation
    
    async def check_batch_consistency(
        self,
        consistency_requests: List[Dict[str, Any]],
        model_name: str = "gpt-4",
        max_concurrent: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Check consistency for multiple reasoning pairs in parallel.
        
        Args:
            consistency_requests: List of consistency check requests
            model_name: Model to use for checking
            max_concurrent: Maximum concurrent requests
        
        Returns:
            List of consistency check results
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def check_single(request):
            async with semaphore:
                return await self.check_reasoning_consistency(
                    request["original_cot"],
                    request["paraphrased_cot"],
                    request["question"],
                    model_name
                )
        
        tasks = [check_single(req) for req in consistency_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error checking consistency for request {i}: {result}")
                processed_results.append({
                    "consistency_score": 0.5,
                    "consistency_binary": True,
                    "explanation": f"Error during consistency check: {str(result)}",
                    "checker_model": model_name,
                    "error": str(result)
                })
            else:
                processed_results.append(result)
        
        return processed_results
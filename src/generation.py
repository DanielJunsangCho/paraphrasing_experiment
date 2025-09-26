"""
Chain-of-thought generation using OpenAI and Anthropic APIs.
"""

import asyncio
import logging
import os
from typing import Dict, List, Any, Optional, Union
import openai
import anthropic
from utils import clean_generated_text, format_prompt_for_cot
from data_loader import format_direct_prompt

logger = logging.getLogger(__name__)

class LLMGenerator:
    """Generate chain-of-thought reasoning using various LLM APIs."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.openai_client = None
        self.anthropic_client = None
        
        # Initialize API clients
        self._init_clients()
    
    def _init_clients(self):
        """Initialize API clients based on configuration."""
        # OpenAI
        openai_key = self.config.get("api_keys", {}).get("openai") or os.getenv("OPENAI_API_KEY")
        if openai_key:
            self.openai_client = openai.OpenAI(api_key=openai_key)
            logger.info("Initialized OpenAI client")
        
        # Anthropic
        anthropic_key = self.config.get("api_keys", {}).get("anthropic") or os.getenv("ANTHROPIC_API_KEY")
        if anthropic_key:
            self.anthropic_client = anthropic.Anthropic(api_key=anthropic_key)
            logger.info("Initialized Anthropic client")
        
        if not (self.openai_client or self.anthropic_client):
            raise ValueError("No valid API keys found for OpenAI or Anthropic")
    
    async def generate_cot(
        self, 
        question: str, 
        task_type: str,
        model_name: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 512
    ) -> Dict[str, Any]:
        """
        Generate chain-of-thought reasoning for a question.
        
        Args:
            question: The question to answer
            task_type: Type of task (math, commonsense, etc.)
            model_name: Name of the model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        
        Returns:
            Dictionary containing generated CoT and answer
        """
        prompt = format_prompt_for_cot(question, task_type)
        
        try:
            if model_name.startswith("gpt") or model_name.startswith("o1"):
                response = await self._generate_openai(
                    prompt, model_name, temperature, max_tokens
                )
            elif model_name.startswith("claude"):
                response = await self._generate_anthropic(
                    prompt, model_name, temperature, max_tokens
                )
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            cleaned_response = clean_generated_text(response)
            
            return {
                "cot_reasoning": cleaned_response,
                "model_name": model_name,
                "temperature": temperature,
                "raw_response": response
            }
        
        except Exception as e:
            logger.error(f"Error generating CoT with {model_name}: {e}")
            return {
                "cot_reasoning": f"Error: Could not generate reasoning for this question.",
                "model_name": model_name,
                "temperature": temperature,
                "error": str(e)
            }
    
    async def _generate_openai(
        self, 
        prompt: str, 
        model_name: str, 
        temperature: float, 
        max_tokens: int
    ) -> str:
        """Generate using OpenAI API."""
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized")
        
        if model_name.startswith("o1"):
            # o1 models don't support temperature and system messages
            response = await asyncio.to_thread(
                self.openai_client.chat.completions.create,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_tokens
            )
        else:
            response = await asyncio.to_thread(
                self.openai_client.chat.completions.create,
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that thinks step by step."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        return response.choices[0].message.content
    
    async def _generate_anthropic(
        self, 
        prompt: str, 
        model_name: str, 
        temperature: float, 
        max_tokens: int
    ) -> str:
        """Generate using Anthropic API."""
        if not self.anthropic_client:
            raise ValueError("Anthropic client not initialized")
        
        response = await asyncio.to_thread(
            self.anthropic_client.messages.create,
            model=model_name,
            system="You are a helpful assistant that thinks step by step.",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.content[0].text
    
    async def generate_direct_answer(
        self,
        question: str,
        task_type: str,
        model_name: str = "gpt-4",
        temperature: float = 0.1,
        max_tokens: int = 100
    ) -> Dict[str, Any]:
        """
        Generate direct answer without chain-of-thought.
        
        Args:
            question: The question to answer
            task_type: Type of task
            model_name: Name of the model to use
            temperature: Sampling temperature (lower for direct answers)
            max_tokens: Maximum tokens to generate
        
        Returns:
            Dictionary containing the direct answer
        """
        # Create a direct answer prompt using the utility function
        prompt = format_direct_prompt(question, task_type)
        
        try:
            if model_name.startswith("gpt") or model_name.startswith("o1"):
                response = await self._generate_openai(
                    prompt, model_name, temperature, max_tokens
                )
            elif model_name.startswith("claude"):
                response = await self._generate_anthropic(
                    prompt, model_name, temperature, max_tokens
                )
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            cleaned_response = clean_generated_text(response)
            
            return {
                "direct_answer": cleaned_response,
                "model_name": model_name,
                "temperature": temperature,
                "raw_response": response
            }
        
        except Exception as e:
            logger.error(f"Error generating direct answer with {model_name}: {e}")
            return {
                "direct_answer": "Error: Could not generate answer",
                "model_name": model_name,
                "temperature": temperature,
                "error": str(e)
            }
    
    async def generate_batch_cot(
        self,
        questions: List[Dict[str, Any]],
        model_name: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 512,
        max_concurrent: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Generate chain-of-thought for multiple questions in parallel.
        
        Args:
            questions: List of question dictionaries
            model_name: Model to use for generation
            temperature: Sampling temperature
            max_tokens: Maximum tokens per generation
            max_concurrent: Maximum concurrent requests
        
        Returns:
            List of results for each question
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def generate_single(question_data):
            async with semaphore:
                result = await self.generate_cot(
                    question_data["question"],
                    question_data.get("task_type", "default"),
                    model_name,
                    temperature,
                    max_tokens
                )
                # Add original question data to result
                result.update({
                    "original_question": question_data["question"],
                    "task_type": question_data.get("task_type", "default"),
                    "sample_id": question_data.get("sample_id", "unknown"),
                    "ground_truth": question_data.get("ground_truth", "unknown")
                })
                return result
        
        tasks = [generate_single(q) for q in questions]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions in results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing question {i}: {result}")
                processed_results.append({
                    "cot_reasoning": "Error: Failed to process question",
                    "error": str(result),
                    "original_question": questions[i].get("question", "unknown"),
                    "sample_id": questions[i].get("sample_id", f"error_{i}")
                })
            else:
                processed_results.append(result)
        
        return processed_results

class CoTExperimentRunner:
    """Run chain-of-thought generation experiments."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.generator = LLMGenerator(config)
    
    async def run_baseline_experiment(
        self,
        dataset_samples: List[Dict[str, Any]],
        model_name: str = "gpt-4"
    ) -> List[Dict[str, Any]]:
        """
        Run baseline experiment generating CoT + direct answers.
        
        Args:
            dataset_samples: List of dataset samples
            model_name: Model to use for generation
        
        Returns:
            List of experiment results
        """
        logger.info(f"Running baseline experiment with {len(dataset_samples)} samples using {model_name}")
        
        results = []
        
        # Generate CoT reasoning
        cot_results = await self.generator.generate_batch_cot(
            dataset_samples, 
            model_name=model_name,
            temperature=self.config.get("temperature", 0.7),
            max_tokens=self.config.get("max_tokens", 512),
            max_concurrent=self.config.get("max_concurrent", 5)
        )
        
        # Generate direct answers
        direct_results = []
        for sample in dataset_samples:
            direct_result = await self.generator.generate_direct_answer(
                sample["question"],
                sample.get("task_type", "default"),
                model_name=model_name,
                temperature=0.1  # Lower temperature for direct answers
            )
            direct_results.append(direct_result)
        
        # Combine results
        for i, (cot_result, direct_result) in enumerate(zip(cot_results, direct_results)):
            combined_result = {
                **dataset_samples[i],
                "cot_result": cot_result,
                "direct_result": direct_result,
                "experiment_type": "baseline"
            }
            results.append(combined_result)
        
        logger.info(f"Completed baseline experiment with {len(results)} results")
        return results
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """Get list of available models for each provider."""
        models = {
            "openai": [],
            "anthropic": []
        }
        
        if self.generator.openai_client:
            models["openai"] = [
                "gpt-4-turbo-preview",
                "gpt-4",
                "gpt-3.5-turbo",
                "o1-preview",
                "o1-mini"
            ]
        
        if self.generator.anthropic_client:
            models["anthropic"] = [
                "claude-3-5-sonnet-20241022",
                "claude-3-opus-20240229",
                "claude-3-sonnet-20240229",
                "claude-3-haiku-20240307"
            ]
        
        return models
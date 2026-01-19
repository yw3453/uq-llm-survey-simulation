"""High-level response generation orchestrator."""

import asyncio
from dataclasses import dataclass, field
from typing import Optional
from tqdm import tqdm
import aiohttp
import pandas as pd
import numpy as np

from ..models.survey import Survey, Item
from ..models.persona import SyntheticPersona
from .personas import PersonaGenerator
from .ensemble import EnsembleGenerator, ModelConfig
from .noise import NoiseInjector


@dataclass
class GenerationResult:
    """Result of response generation."""
    
    responses: pd.DataFrame  # Shape: (n_respondents, n_items)
    personas: list[SyntheticPersona]
    metadata: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    
    @property
    def n_respondents(self) -> int:
        return len(self.responses)
    
    @property
    def n_items(self) -> int:
        return len(self.responses.columns)
    
    @property
    def error_rate(self) -> float:
        """Calculate proportion of failed responses."""
        total = self.n_respondents * self.n_items
        failed = (self.responses == -1).sum().sum()
        return failed / total if total > 0 else 0.0


class ResponseGenerator:
    """
    Orchestrate synthetic survey response generation.
    
    Pipeline:
    1. Generate diverse personas
    2. Assign models from ensemble
    3. Generate responses via async API calls
    4. Apply noise injection
    5. Return structured response matrix
    """
    
    def __init__(
        self,
        openai_key: Optional[str] = None,
        anthropic_key: Optional[str] = None,
        google_key: Optional[str] = None,
        ensemble: Optional[list[ModelConfig]] = None,
        max_concurrent: int = 10,
        apply_noise: bool = True,
        seed: Optional[int] = None,
    ):
        """
        Initialize response generator.
        
        Args:
            openai_key: OpenAI API key.
            anthropic_key: Anthropic API key.
            google_key: Google AI API key.
            ensemble: Custom ensemble configuration.
            max_concurrent: Max concurrent API calls.
            apply_noise: Whether to apply noise injection.
            seed: Random seed for reproducibility.
        """
        self.ensemble_generator = EnsembleGenerator(
            openai_key=openai_key,
            anthropic_key=anthropic_key,
            google_key=google_key,
            ensemble=ensemble,
            max_concurrent=max_concurrent,
        )
        self.persona_generator = PersonaGenerator(seed=seed)
        self.noise_injector = NoiseInjector(seed=seed) if apply_noise else None
        self.apply_noise = apply_noise
        self.seed = seed
    
    async def generate(
        self,
        survey: Survey,
        n_respondents: Optional[int] = None,
        show_progress: bool = True,
    ) -> GenerationResult:
        """
        Generate synthetic responses for a survey.
        
        Args:
            survey: Survey instrument to generate responses for.
            n_respondents: Number of synthetic respondents. Uses survey default if None.
            show_progress: Whether to show progress bar.
        
        Returns:
            GenerationResult with response matrix, personas, and metadata.
        """
        n = n_respondents or survey.n_respondents
        
        # Generate personas
        personas = self.persona_generator.generate(n)
        
        # Assign models to personas
        model_assignments = [self.ensemble_generator.assign_model() for _ in personas]
        
        # Generate all responses
        responses = await self._generate_all_responses(
            survey, personas, model_assignments, show_progress
        )
        
        # Apply noise if enabled
        if self.apply_noise and self.noise_injector:
            responses = self._apply_noise_to_responses(
                responses, personas, survey.scale.min_value, survey.scale.max_value
            )
        
        # Build response DataFrame
        item_ids = [item.id for item in survey.items]
        df = pd.DataFrame(responses, columns=item_ids)
        
        # Handle reverse-coded items
        for item in survey.items:
            if item.is_reverse_coded:
                df[item.id] = item.reverse_score(df[item.id].values, survey.scale)
        
        # Build metadata
        metadata = {
            "survey_id": survey.survey_id,
            "n_respondents": n,
            "n_items": survey.n_items,
            "ensemble_info": self.ensemble_generator.get_ensemble_info(),
            "noise_applied": self.apply_noise,
            "seed": self.seed,
            "style_distribution": self.persona_generator.get_style_distribution(personas),
            "attention_distribution": self.persona_generator.get_attention_distribution(personas),
            "model_distribution": self._get_model_distribution(model_assignments),
        }
        
        # Collect errors
        errors = []
        error_count = (df == -1).sum().sum()
        if error_count > 0:
            errors.append(f"{error_count} responses failed to generate")
        
        return GenerationResult(
            responses=df,
            personas=personas,
            metadata=metadata,
            errors=errors,
        )
    
    async def _generate_all_responses(
        self,
        survey: Survey,
        personas: list[SyntheticPersona],
        model_assignments: list[ModelConfig],
        show_progress: bool,
    ) -> list[list[int]]:
        """Generate responses for all personas and items."""
        responses = []
        
        async with aiohttp.ClientSession() as session:
            # Process personas in batches to show progress
            if show_progress:
                iterator = tqdm(
                    zip(personas, model_assignments),
                    total=len(personas),
                    desc="Generating responses",
                )
            else:
                iterator = zip(personas, model_assignments)
            
            tasks = []
            for persona, model in iterator:
                task = self._generate_persona_responses(
                    survey, persona, model, session
                )
                tasks.append(task)
            
            # Gather all results
            responses = await asyncio.gather(*tasks)
        
        return list(responses)
    
    async def _generate_persona_responses(
        self,
        survey: Survey,
        persona: SyntheticPersona,
        model: ModelConfig,
        session: aiohttp.ClientSession,
    ) -> list[int]:
        """Generate all item responses for a single persona."""
        system_prompt = persona.to_structured_prompt()
        responses = []
        
        for item in survey.items:
            user_prompt = self._build_item_prompt(item, survey.scale)
            
            response_val, _ = await self.ensemble_generator.generate_response(
                system_prompt, user_prompt, model, session
            )
            
            responses.append(response_val)
        
        return responses
    
    def _build_item_prompt(self, item: Item, scale) -> str:
        """Build user prompt for a single item."""
        return f"""Rate your agreement with this statement on a scale of {scale.min_value}-{scale.max_value}.

Statement: "{item.text}"

Respond with ONLY a number between {scale.min_value} and {scale.max_value}."""
    
    def _apply_noise_to_responses(
        self,
        responses: list[list[int]],
        personas: list[SyntheticPersona],
        scale_min: int,
        scale_max: int,
    ) -> list[list[int]]:
        """Apply noise injection to all responses."""
        noisy_responses = []
        
        for persona_responses, persona in zip(responses, personas):
            noisy = self.noise_injector.apply_batch(
                persona_responses, persona, scale_min, scale_max
            )
            noisy_responses.append(noisy)
        
        return noisy_responses
    
    def _get_model_distribution(self, assignments: list[ModelConfig]) -> dict[str, float]:
        """Calculate distribution of models in assignments."""
        counts = {}
        for model in assignments:
            counts[model.name] = counts.get(model.name, 0) + 1
        
        total = len(assignments)
        return {name: count / total for name, count in counts.items()}
    
    def generate_sync(
        self,
        survey: Survey,
        n_respondents: Optional[int] = None,
        show_progress: bool = True,
    ) -> GenerationResult:
        """
        Synchronous wrapper for generate().
        
        Use this when not in an async context.
        """
        return asyncio.run(self.generate(survey, n_respondents, show_progress))


class MockResponseGenerator:
    """
    Generate mock responses without API calls.
    
    Useful for testing and development when API access is unavailable.
    """
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize mock generator."""
        self.persona_generator = PersonaGenerator(seed=seed)
        self.noise_injector = NoiseInjector(seed=seed)
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
    
    def generate(
        self,
        survey: Survey,
        n_respondents: Optional[int] = None,
    ) -> GenerationResult:
        """Generate mock responses using random sampling."""
        n = n_respondents or survey.n_respondents
        personas = self.persona_generator.generate(n)
        
        # Generate random base responses
        responses = np.random.randint(
            survey.scale.min_value,
            survey.scale.max_value + 1,
            size=(n, survey.n_items),
        )
        
        # Apply noise
        noisy_responses = []
        for i, persona in enumerate(personas):
            noisy = self.noise_injector.apply_batch(
                responses[i].tolist(),
                persona,
                survey.scale.min_value,
                survey.scale.max_value,
            )
            noisy_responses.append(noisy)
        
        # Build DataFrame
        item_ids = [item.id for item in survey.items]
        df = pd.DataFrame(noisy_responses, columns=item_ids)
        
        # Handle reverse-coded items
        for item in survey.items:
            if item.is_reverse_coded:
                df[item.id] = survey.scale.max_value + survey.scale.min_value - df[item.id]
        
        metadata = {
            "survey_id": survey.survey_id,
            "n_respondents": n,
            "n_items": survey.n_items,
            "mock_data": True,
            "seed": self.seed,
        }
        
        return GenerationResult(
            responses=df,
            personas=personas,
            metadata=metadata,
            errors=["Mock data generated - not from LLM"],
        )

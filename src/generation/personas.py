"""Persona generator for synthetic survey respondents."""

import random
from typing import Optional

from ..models.persona import (
    SyntheticPersona,
    ResponseStyle,
    AttentionLevel,
    PersonaConfig,
)


class PersonaGenerator:
    """
    Generate diverse synthetic personas for survey response simulation.
    
    Personas include demographic attributes and response style tendencies
    that condition LLM behavior to produce varied, realistic responses.
    """
    
    def __init__(self, config: Optional[PersonaConfig] = None, seed: Optional[int] = None):
        """
        Initialize persona generator.
        
        Args:
            config: Configuration for demographic and style distributions.
                   Uses defaults if not provided.
            seed: Random seed for reproducibility.
        """
        self.config = config or PersonaConfig()
        if seed is not None:
            random.seed(seed)
    
    def generate(self, n: int = 300) -> list[SyntheticPersona]:
        """
        Generate n synthetic personas.
        
        Args:
            n: Number of personas to generate. Default 300 based on
               convergence analysis showing α estimates stabilize within
               ±0.02 after n≈200 for synthetic data.
        
        Returns:
            List of SyntheticPersona instances with varied demographics
            and response style tendencies.
        """
        personas = []
        for i in range(n):
            persona = self._generate_single(i)
            personas.append(persona)
        return personas
    
    def _generate_single(self, index: int) -> SyntheticPersona:
        """Generate a single persona with sampled attributes."""
        # Sample demographics
        age = random.randint(*self.config.age_range)
        gender = random.choices(
            self.config.genders, 
            weights=self.config.gender_weights
        )[0]
        education = random.choices(
            self.config.education_levels,
            weights=self.config.education_weights
        )[0]
        
        # Sample response style
        styles = list(self.config.style_weights.keys())
        weights = list(self.config.style_weights.values())
        response_style = random.choices(styles, weights=weights)[0]
        
        # Sample attention level
        attention_level = self._sample_attention_level()
        
        # Calculate acquiescence tendency based on style
        if response_style == ResponseStyle.ACQUIESCENT:
            acquiescence = random.uniform(0.6, 0.9)
        elif response_style == ResponseStyle.DISACQUIESCENT:
            acquiescence = random.uniform(0.1, 0.3)
        else:
            acquiescence = random.uniform(0.3, 0.5)
        
        return SyntheticPersona(
            id=f"p{index:04d}",
            age=age,
            gender=gender,
            education=education,
            response_style=response_style,
            attention_level=attention_level,
            acquiescence_tendency=acquiescence,
        )
    
    def _sample_attention_level(self) -> AttentionLevel:
        """Sample attention level based on configured proportions."""
        r = random.random()
        if r < self.config.attention_high_proportion:
            return AttentionLevel.HIGH
        elif r < self.config.attention_high_proportion + self.config.attention_moderate_proportion:
            return AttentionLevel.MODERATE
        else:
            return AttentionLevel.LOW
    
    def generate_stratified(
        self,
        n: int = 300,
        age_strata: Optional[list[tuple[int, int, float]]] = None,
    ) -> list[SyntheticPersona]:
        """
        Generate personas with stratified sampling for age.
        
        Args:
            n: Total number of personas.
            age_strata: List of (min_age, max_age, proportion) tuples.
                       If None, uses uniform age distribution.
        
        Returns:
            List of SyntheticPersona with stratified demographics.
        """
        if age_strata is None:
            return self.generate(n)
        
        personas = []
        for min_age, max_age, proportion in age_strata:
            n_stratum = int(n * proportion)
            for i in range(n_stratum):
                # Temporarily override age range
                original_range = self.config.age_range
                self.config.age_range = (min_age, max_age)
                persona = self._generate_single(len(personas))
                self.config.age_range = original_range
                personas.append(persona)
        
        # Fill remaining slots if rounding caused shortfall
        while len(personas) < n:
            personas.append(self._generate_single(len(personas)))
        
        random.shuffle(personas)
        return personas[:n]
    
    def get_style_distribution(self, personas: list[SyntheticPersona]) -> dict[str, float]:
        """
        Calculate actual response style distribution in a persona set.
        
        Useful for verifying the generated distribution matches expectations.
        """
        counts = {}
        for persona in personas:
            style = persona.response_style.value
            counts[style] = counts.get(style, 0) + 1
        
        total = len(personas)
        return {style: count / total for style, count in counts.items()}
    
    def get_attention_distribution(self, personas: list[SyntheticPersona]) -> dict[str, float]:
        """Calculate actual attention level distribution in a persona set."""
        counts = {}
        for persona in personas:
            level = persona.attention_level.name
            counts[level] = counts.get(level, 0) + 1
        
        total = len(personas)
        return {level: count / total for level, count in counts.items()}

"""Noise injection to counteract LLM over-coherence."""

import random
import numpy as np
from typing import Optional

from ..models.persona import SyntheticPersona, ResponseStyle, AttentionLevel


class NoiseInjector:
    """
    Inject realistic noise into LLM-generated responses.
    
    Research basis:
    - LLM responses show 30-50% reduced variance vs humans (uq-llm-survey-simulation)
    - GPT-4 exhibits 1.2 SD social desirability shift (Salecha et al., 2024)
    
    This adds random noise but does NOT fix systematic biases like inflated
    inter-item correlations. Random noise reduces signal without addressing
    the underlying issue of semantic over-coherence.
    
    Warning: This is a heuristic mitigation, not a principled correction.
    """
    
    def __init__(
        self,
        random_jitter_prob: float = 0.10,
        seed: Optional[int] = None,
    ):
        """
        Initialize noise injector.
        
        Args:
            random_jitter_prob: Probability of applying random ±1 jitter.
                               Default 0.10 (10%), increased from typical 8%
                               to add more variance.
            seed: Random seed for reproducibility.
        """
        self.random_jitter_prob = random_jitter_prob
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def apply(
        self,
        response: int,
        persona: SyntheticPersona,
        previous_responses: list[int],
        scale_min: int = 1,
        scale_max: int = 5,
    ) -> int:
        """
        Apply noise to a single response based on persona characteristics.
        
        Args:
            response: Original LLM response value.
            persona: Persona that generated the response.
            previous_responses: List of previous responses in this survey
                              (for straight-lining detection).
            scale_min: Minimum scale value.
            scale_max: Maximum scale value.
        
        Returns:
            Potentially modified response value.
        """
        # Handle invalid responses
        if response < scale_min or response > scale_max:
            return random.randint(scale_min, scale_max)
        
        noisy = response
        
        # 1. Attention-based random responding
        # If attention drops below threshold, respond randomly
        attention_threshold = persona.attention_level.value
        if random.random() > attention_threshold:
            return random.randint(scale_min, scale_max)
        
        # 2. Apply response style effects
        noisy = self._apply_style(
            noisy, persona, previous_responses, scale_min, scale_max
        )
        
        # 3. Random jitter (independent of style)
        if random.random() < self.random_jitter_prob:
            jitter = random.choice([-1, 1])
            noisy = max(scale_min, min(scale_max, noisy + jitter))
        
        return noisy
    
    def _apply_style(
        self,
        response: int,
        persona: SyntheticPersona,
        previous_responses: list[int],
        scale_min: int,
        scale_max: int,
    ) -> int:
        """Apply response style modifications."""
        style = persona.response_style
        mid = (scale_min + scale_max) // 2
        
        if style == ResponseStyle.ACQUIESCENT:
            # Shift toward agreement (higher values)
            if random.random() < persona.acquiescence_tendency:
                response = min(scale_max, response + 1)
        
        elif style == ResponseStyle.DISACQUIESCENT:
            # Shift toward disagreement (lower values)
            if random.random() < 0.5:
                response = max(scale_min, response - 1)
        
        elif style == ResponseStyle.EXTREME:
            # Collapse to endpoints
            if random.random() < 0.6:
                response = scale_min if response <= mid else scale_max
        
        elif style == ResponseStyle.MIDPOINT:
            # Pull toward center
            if random.random() < 0.4:
                response = mid
        
        elif style == ResponseStyle.STRAIGHT_LINER:
            # Repeat previous response
            if previous_responses and random.random() < 0.7:
                response = previous_responses[-1]
        
        return response
    
    def apply_batch(
        self,
        responses: list[int],
        persona: SyntheticPersona,
        scale_min: int = 1,
        scale_max: int = 5,
    ) -> list[int]:
        """
        Apply noise to a batch of responses for a single persona.
        
        Maintains response history for straight-lining simulation.
        
        Args:
            responses: List of original responses.
            persona: Persona that generated responses.
            scale_min: Minimum scale value.
            scale_max: Maximum scale value.
        
        Returns:
            List of noise-injected responses.
        """
        noisy_responses = []
        history = []
        
        for response in responses:
            noisy = self.apply(response, persona, history, scale_min, scale_max)
            noisy_responses.append(noisy)
            history.append(noisy)
        
        return noisy_responses


class VarianceAdjuster:
    """
    Adjust response variance to match target human variance.
    
    This is a more principled approach than random noise injection.
    It stretches or compresses the response distribution to match
    expected human variance while preserving rank order.
    
    WARNING: This is experimental and may introduce artifacts.
    """
    
    def __init__(self, target_std_ratio: float = 1.35):
        """
        Initialize variance adjuster.
        
        Args:
            target_std_ratio: Ratio of target SD to observed SD.
                            Default 1.35 assumes LLM responses have
                            ~74% of human variance (1/0.74 ≈ 1.35).
        """
        self.target_std_ratio = target_std_ratio
    
    def adjust(
        self,
        responses: np.ndarray,
        scale_min: int = 1,
        scale_max: int = 5,
    ) -> np.ndarray:
        """
        Adjust variance of response array.
        
        Args:
            responses: Array of responses (n_respondents x n_items).
            scale_min: Minimum scale value.
            scale_max: Maximum scale value.
        
        Returns:
            Variance-adjusted responses (rounded to integers).
        """
        mean = np.mean(responses, axis=0, keepdims=True)
        
        # Center, scale, then re-center
        centered = responses - mean
        scaled = centered * self.target_std_ratio
        adjusted = scaled + mean
        
        # Clip to valid range and round
        adjusted = np.clip(adjusted, scale_min, scale_max)
        adjusted = np.round(adjusted).astype(int)
        
        return adjusted

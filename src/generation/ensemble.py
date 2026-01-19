"""Multi-model ensemble for response generation."""

import asyncio
import random
from dataclasses import dataclass, field
from typing import Optional, Any
import aiohttp


@dataclass
class ModelConfig:
    """Configuration for a single LLM model."""
    
    name: str
    provider: str  # "openai", "anthropic", "google"
    weight: float  # Weight in ensemble (should sum to 1.0)
    temperature: float = 0.9
    top_p: float = 0.95
    max_tokens: int = 10
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "provider": self.provider,
            "weight": self.weight,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }


# Default ensemble configuration
# Gemini weighted higher due to empirical variance advantages
DEFAULT_ENSEMBLE = [
    ModelConfig("gpt-4o", "openai", 0.30, 0.9),
    ModelConfig("claude-3-5-sonnet-20241022", "anthropic", 0.30, 0.9),
    ModelConfig("gemini-2.0-flash", "google", 0.40, 1.0),
]


@dataclass
class APIClients:
    """Container for API clients."""
    
    openai_key: Optional[str] = None
    anthropic_key: Optional[str] = None
    google_key: Optional[str] = None
    
    def has_provider(self, provider: str) -> bool:
        """Check if credentials exist for a provider."""
        if provider == "openai":
            return bool(self.openai_key)
        elif provider == "anthropic":
            return bool(self.anthropic_key)
        elif provider == "google":
            return bool(self.google_key)
        return False


class EnsembleGenerator:
    """
    Generate survey responses using weighted model ensemble.
    
    Temperature 0.9-1.0 increases response variance to counteract LLM over-coherence.
    Multiple models provide diversity in response patterns.
    """
    
    def __init__(
        self,
        openai_key: Optional[str] = None,
        anthropic_key: Optional[str] = None,
        google_key: Optional[str] = None,
        ensemble: Optional[list[ModelConfig]] = None,
        max_concurrent: int = 10,
        max_retries: int = 3,
    ):
        """
        Initialize ensemble generator.
        
        Args:
            openai_key: OpenAI API key.
            anthropic_key: Anthropic API key.
            google_key: Google AI API key.
            ensemble: List of ModelConfig for ensemble. Uses DEFAULT_ENSEMBLE if None.
            max_concurrent: Maximum concurrent API requests.
            max_retries: Maximum retry attempts for failed calls.
        """
        self.clients = APIClients(openai_key, anthropic_key, google_key)
        self.ensemble = ensemble or DEFAULT_ENSEMBLE
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self._semaphore: Optional[asyncio.Semaphore] = None
        
        # Filter ensemble to only available providers
        self._available_models = self._filter_available_models()
        if not self._available_models:
            raise ValueError(
                "No API keys provided for any model in the ensemble. "
                "Please provide at least one of: openai_key, anthropic_key, google_key"
            )
        
        # Renormalize weights
        total_weight = sum(m.weight for m in self._available_models)
        for model in self._available_models:
            model.weight = model.weight / total_weight
    
    def _filter_available_models(self) -> list[ModelConfig]:
        """Filter ensemble to only models with available API keys."""
        available = []
        for model in self.ensemble:
            if self.clients.has_provider(model.provider):
                available.append(model)
        return available
    
    def assign_model(self) -> ModelConfig:
        """Assign a model based on ensemble weights."""
        r = random.random()
        cumulative = 0.0
        for model in self._available_models:
            cumulative += model.weight
            if r < cumulative:
                return model
        return self._available_models[-1]
    
    async def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        model_config: ModelConfig,
        session: aiohttp.ClientSession,
    ) -> tuple[int, str]:
        """
        Generate a single response using the specified model.
        
        Args:
            system_prompt: System/persona prompt.
            user_prompt: User prompt with the survey item.
            model_config: Model configuration to use.
            session: aiohttp session for requests.
        
        Returns:
            Tuple of (response_value, model_name) or (-1, error_message) on failure.
        """
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        
        async with self._semaphore:
            for attempt in range(self.max_retries):
                try:
                    if model_config.provider == "openai":
                        response = await self._call_openai(
                            system_prompt, user_prompt, model_config, session
                        )
                    elif model_config.provider == "anthropic":
                        response = await self._call_anthropic(
                            system_prompt, user_prompt, model_config, session
                        )
                    elif model_config.provider == "google":
                        response = await self._call_google(
                            system_prompt, user_prompt, model_config, session
                        )
                    else:
                        return -1, f"Unknown provider: {model_config.provider}"
                    
                    # Parse numeric response
                    parsed = self._parse_response(response)
                    return parsed, model_config.name
                    
                except Exception as e:
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return -1, f"ERROR after {self.max_retries} attempts: {str(e)}"
        
        return -1, "ERROR: Unknown failure"
    
    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelConfig,
        session: aiohttp.ClientSession,
    ) -> str:
        """Call OpenAI API."""
        payload = {
            "model": config.name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.clients.openai_key}",
            "Content-Type": "application/json",
        }
        
        async with session.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"OpenAI API error {response.status}: {error_text}")
            
            result = await response.json()
            return result["choices"][0]["message"]["content"]
    
    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelConfig,
        session: aiohttp.ClientSession,
    ) -> str:
        """Call Anthropic API."""
        payload = {
            "model": config.name,
            "messages": [
                {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"},
            ],
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
        }
        headers = {
            "x-api-key": self.clients.anthropic_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        
        async with session.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Anthropic API error {response.status}: {error_text}")
            
            result = await response.json()
            return result["content"][0]["text"]
    
    async def _call_google(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelConfig,
        session: aiohttp.ClientSession,
    ) -> str:
        """Call Google Gemini API."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{config.name}:generateContent"
            f"?key={self.clients.google_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{system_prompt}\n\n{user_prompt}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": config.temperature,
                "topP": config.top_p,
                "maxOutputTokens": config.max_tokens,
            }
        }
        
        async with session.post(
            url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Google API error {response.status}: {error_text}")
            
            result = await response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
    
    def _parse_response(self, response: str) -> int:
        """
        Parse numeric response from LLM output.
        
        Extracts the first digit found in the response.
        Returns -1 if no valid number found.
        """
        import re
        
        # Clean and find digits
        response = response.strip()
        
        # Try to find a standalone digit 1-5
        match = re.search(r'\b([1-5])\b', response)
        if match:
            return int(match.group(1))
        
        # Fall back to first digit
        match = re.search(r'(\d)', response)
        if match:
            digit = int(match.group(1))
            if 1 <= digit <= 5:
                return digit
        
        return -1
    
    def get_ensemble_info(self) -> dict:
        """Return information about the current ensemble configuration."""
        return {
            "available_models": [m.to_dict() for m in self._available_models],
            "total_models": len(self._available_models),
            "max_concurrent": self.max_concurrent,
            "max_retries": self.max_retries,
        }

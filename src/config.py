"""Configuration management for survey validator."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import json


@dataclass
class APIConfig:
    """API configuration for LLM providers."""
    
    openai_key: Optional[str] = None
    anthropic_key: Optional[str] = None
    google_key: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "APIConfig":
        """Load API keys from environment variables."""
        return cls(
            openai_key=os.getenv("OPENAI_API_KEY"),
            anthropic_key=os.getenv("ANTHROPIC_API_KEY"),
            google_key=os.getenv("GOOGLE_API_KEY"),
        )
    
    def has_any_key(self) -> bool:
        """Check if any API key is configured."""
        return bool(self.openai_key or self.anthropic_key or self.google_key)
    
    def available_providers(self) -> list[str]:
        """List providers with available keys."""
        providers = []
        if self.openai_key:
            providers.append("openai")
        if self.anthropic_key:
            providers.append("anthropic")
        if self.google_key:
            providers.append("google")
        return providers


@dataclass
class GenerationConfig:
    """Configuration for response generation."""
    
    n_respondents: int = 300
    max_concurrent: int = 10
    max_retries: int = 3
    apply_noise: bool = True
    seed: Optional[int] = None
    
    # Model settings
    temperature: float = 0.9
    top_p: float = 0.95


@dataclass
class AnalysisConfig:
    """Configuration for psychometric analysis."""
    
    ci_level: float = 0.95
    min_item_total_corr: float = 0.30
    max_alpha_increase: float = 0.05
    run_factor_analysis: bool = True
    max_factors: int = 10


@dataclass
class Config:
    """Complete configuration for survey validator."""
    
    api: APIConfig = field(default_factory=APIConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    
    # Paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    output_dir: Path = field(default_factory=lambda: Path("output"))
    calibration_file: Optional[Path] = None
    
    @classmethod
    def from_env(cls) -> "Config":
        """Create config with API keys from environment."""
        return cls(api=APIConfig.from_env())
    
    @classmethod
    def from_file(cls, path: str) -> "Config":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        config = cls()
        
        # API config (keys should come from env, not file)
        config.api = APIConfig.from_env()
        
        # Generation config
        if "generation" in data:
            gen = data["generation"]
            config.generation = GenerationConfig(
                n_respondents=gen.get("n_respondents", 300),
                max_concurrent=gen.get("max_concurrent", 10),
                max_retries=gen.get("max_retries", 3),
                apply_noise=gen.get("apply_noise", True),
                seed=gen.get("seed"),
                temperature=gen.get("temperature", 0.9),
                top_p=gen.get("top_p", 0.95),
            )
        
        # Analysis config
        if "analysis" in data:
            ana = data["analysis"]
            config.analysis = AnalysisConfig(
                ci_level=ana.get("ci_level", 0.95),
                min_item_total_corr=ana.get("min_item_total_corr", 0.30),
                max_alpha_increase=ana.get("max_alpha_increase", 0.05),
                run_factor_analysis=ana.get("run_factor_analysis", True),
                max_factors=ana.get("max_factors", 10),
            )
        
        # Paths
        if "data_dir" in data:
            config.data_dir = Path(data["data_dir"])
        if "output_dir" in data:
            config.output_dir = Path(data["output_dir"])
        if "calibration_file" in data:
            config.calibration_file = Path(data["calibration_file"])
        
        return config
    
    def to_dict(self) -> dict:
        """Convert to dictionary (excluding API keys)."""
        return {
            "generation": {
                "n_respondents": self.generation.n_respondents,
                "max_concurrent": self.generation.max_concurrent,
                "max_retries": self.generation.max_retries,
                "apply_noise": self.generation.apply_noise,
                "seed": self.generation.seed,
                "temperature": self.generation.temperature,
                "top_p": self.generation.top_p,
            },
            "analysis": {
                "ci_level": self.analysis.ci_level,
                "min_item_total_corr": self.analysis.min_item_total_corr,
                "max_alpha_increase": self.analysis.max_alpha_increase,
                "run_factor_analysis": self.analysis.run_factor_analysis,
                "max_factors": self.analysis.max_factors,
            },
            "data_dir": str(self.data_dir),
            "output_dir": str(self.output_dir),
            "calibration_file": str(self.calibration_file) if self.calibration_file else None,
        }
    
    def save(self, path: str) -> None:
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# Global default config
DEFAULT_CONFIG = Config.from_env()


def get_config() -> Config:
    """Get the global default configuration."""
    return DEFAULT_CONFIG


def set_config(config: Config) -> None:
    """Set the global default configuration."""
    global DEFAULT_CONFIG
    DEFAULT_CONFIG = config

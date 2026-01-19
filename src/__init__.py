"""
Survey Validator POC

A tool for validating survey instruments using LLM-generated synthetic responses.

WARNING: All metrics are computed from synthetic data and are preliminary estimates.
Human pilot data is required for certification-grade validation.
"""

from .models import (
    Survey,
    Item,
    Scale,
    SyntheticPersona,
    ResponseStyle,
    AttentionLevel,
    ValidationReport,
)
from .generation import (
    PersonaGenerator,
    ResponseGenerator,
    EnsembleGenerator,
    NoiseInjector,
)
from .psychometrics import (
    ReliabilityCalculator,
    FactorAnalyzer,
    ItemDiagnosticsCalculator,
    Calibrator,
)
from .reporting import ReportGenerator
from .config import Config, get_config, set_config

__version__ = "0.1.0"

__all__ = [
    # Models
    "Survey",
    "Item",
    "Scale",
    "SyntheticPersona",
    "ResponseStyle",
    "AttentionLevel",
    "ValidationReport",
    # Generation
    "PersonaGenerator",
    "ResponseGenerator",
    "EnsembleGenerator",
    "NoiseInjector",
    # Psychometrics
    "ReliabilityCalculator",
    "FactorAnalyzer",
    "ItemDiagnosticsCalculator",
    "Calibrator",
    # Reporting
    "ReportGenerator",
    # Config
    "Config",
    "get_config",
    "set_config",
]

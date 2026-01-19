"""Validation report models."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class ReliabilityReport:
    """Reliability metrics from psychometric analysis."""
    
    data_source: str = "SYNTHETIC"
    raw_cronbach_alpha: float = 0.0
    raw_alpha_ci_lower: float = 0.0
    raw_alpha_ci_upper: float = 0.0
    mcdonald_omega: Optional[float] = None
    n_items: int = 0
    n_respondents: int = 0
    warnings: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "data_source": self.data_source,
            "raw_cronbach_alpha": round(self.raw_cronbach_alpha, 4),
            "raw_alpha_ci": [
                round(self.raw_alpha_ci_lower, 4),
                round(self.raw_alpha_ci_upper, 4),
            ],
            "mcdonald_omega": round(self.mcdonald_omega, 4) if self.mcdonald_omega else None,
            "n_items": self.n_items,
            "n_respondents": self.n_respondents,
            "warnings": self.warnings,
        }


@dataclass
class FactorReport:
    """Factor analysis results."""
    
    n_factors_extracted: int = 0
    n_factors_recommended: int = 0
    total_variance_explained: float = 0.0
    factor_loadings: dict[str, list[float]] = field(default_factory=dict)
    eigenvalues: list[float] = field(default_factory=list)
    kmo_value: Optional[float] = None
    bartlett_p_value: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "n_factors_extracted": self.n_factors_extracted,
            "n_factors_recommended": self.n_factors_recommended,
            "total_variance_explained": round(self.total_variance_explained, 4),
            "factor_loadings": {
                k: [round(v, 4) for v in vals] 
                for k, vals in self.factor_loadings.items()
            },
            "eigenvalues": [round(e, 4) for e in self.eigenvalues],
            "kmo_value": round(self.kmo_value, 4) if self.kmo_value else None,
            "bartlett_p_value": self.bartlett_p_value,
            "warnings": self.warnings,
        }


@dataclass
class ItemDiagnosticsReport:
    """Item-level diagnostic metrics."""
    
    item_total_correlations: dict[str, float] = field(default_factory=dict)
    alpha_if_deleted: dict[str, float] = field(default_factory=dict)
    item_means: dict[str, float] = field(default_factory=dict)
    item_std_devs: dict[str, float] = field(default_factory=dict)
    flagged_items: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "item_total_correlations": {
                k: round(v, 4) for k, v in self.item_total_correlations.items()
            },
            "alpha_if_deleted": {
                k: round(v, 4) for k, v in self.alpha_if_deleted.items()
            },
            "item_means": {
                k: round(v, 4) for k, v in self.item_means.items()
            },
            "item_std_devs": {
                k: round(v, 4) for k, v in self.item_std_devs.items()
            },
            "flagged_items": self.flagged_items,
            "warnings": self.warnings,
        }


@dataclass
class CalibrationReport:
    """Calibration applied to synthetic metrics."""
    
    calibration_factor: float = 1.0
    calibration_domain: str = "general"
    calibrated_alpha: float = 0.0
    calibrated_ci_lower: float = 0.0
    calibrated_ci_upper: float = 0.0
    confidence_level: str = "LOW"
    calibration_source: str = "empirical_factors.json"
    warnings: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "calibration_factor": round(self.calibration_factor, 4),
            "calibration_domain": self.calibration_domain,
            "calibrated_alpha": round(self.calibrated_alpha, 4),
            "calibrated_alpha_ci": [
                round(self.calibrated_ci_lower, 4),
                round(self.calibrated_ci_upper, 4),
            ],
            "confidence_level": self.confidence_level,
            "calibration_source": self.calibration_source,
            "warnings": self.warnings,
        }


MANDATORY_DISCLAIMER = """This report is based on synthetic (LLM-generated) responses. 
All metrics are preliminary estimates with substantial uncertainty. 
Human pilot data (n≥100) is REQUIRED for certification-grade validation. 
Synthetic responses exhibit systematic biases including reduced variance and 
inflated inter-item correlations. Do not use for final survey certification."""


@dataclass
class ValidationReport:
    """Complete validation report for a survey."""
    
    survey_id: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    status: str = "completed"
    
    # Psychometric estimates (synthetic data)
    reliability: ReliabilityReport = field(default_factory=ReliabilityReport)
    factor_structure: FactorReport = field(default_factory=FactorReport)
    item_diagnostics: ItemDiagnosticsReport = field(default_factory=ItemDiagnosticsReport)
    
    # Calibration metadata
    calibration: CalibrationReport = field(default_factory=CalibrationReport)
    
    # Warnings and disclaimers
    warnings: list[str] = field(default_factory=list)
    mandatory_disclaimer: str = MANDATORY_DISCLAIMER
    
    # Response generation metadata
    generation_metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "survey_id": self.survey_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "reliability": self.reliability.to_dict(),
            "factor_structure": self.factor_structure.to_dict(),
            "item_diagnostics": self.item_diagnostics.to_dict(),
            "calibration": self.calibration.to_dict(),
            "confidence_level": self.calibration.confidence_level,
            "warnings": self.warnings,
            "mandatory_disclaimer": self.mandatory_disclaimer,
            "generation_metadata": self.generation_metadata,
        }
    
    def add_warning(self, warning: str) -> None:
        """Add a warning if not already present."""
        if warning not in self.warnings:
            self.warnings.append(warning)
    
    def summary(self) -> str:
        """Return human-readable summary."""
        lines = [
            f"Survey Validation Report: {self.survey_id}",
            f"Generated: {self.timestamp}",
            "-" * 50,
            f"Reliability (raw α): {self.reliability.raw_cronbach_alpha:.3f} "
            f"[{self.reliability.raw_alpha_ci_lower:.3f}, {self.reliability.raw_alpha_ci_upper:.3f}]",
        ]
        
        if self.calibration.calibrated_alpha > 0:
            lines.append(
                f"Reliability (calibrated α): {self.calibration.calibrated_alpha:.3f} "
                f"[{self.calibration.calibrated_ci_lower:.3f}, {self.calibration.calibrated_ci_upper:.3f}]"
            )
        
        if self.reliability.mcdonald_omega:
            lines.append(f"McDonald's ω: {self.reliability.mcdonald_omega:.3f}")
        
        lines.append(f"Confidence Level: {self.calibration.confidence_level}")
        
        if self.item_diagnostics.flagged_items:
            lines.append(f"\nFlagged Items ({len(self.item_diagnostics.flagged_items)}):")
            for item in self.item_diagnostics.flagged_items:
                lines.append(f"  - {item.get('id', 'unknown')}: {item.get('reason', 'unknown')}")
        
        if self.warnings:
            lines.append(f"\nWarnings ({len(self.warnings)}):")
            for warning in self.warnings:
                lines.append(f"  ⚠ {warning}")
        
        lines.append("\n" + "-" * 50)
        lines.append("DISCLAIMER: " + self.mandatory_disclaimer.replace("\n", " "))
        
        return "\n".join(lines)

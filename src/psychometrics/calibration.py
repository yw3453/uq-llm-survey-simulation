"""Calibration for synthetic psychometric estimates."""

import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class CalibrationResult:
    """Result of applying calibration to synthetic metrics."""
    
    raw_alpha: float
    calibration_factor: float
    calibrated_alpha: float
    raw_ci: tuple[float, float]
    calibrated_ci: tuple[float, float]
    confidence_level: str
    domain: str
    calibration_source: str
    warnings: list[str] = field(default_factory=list)


# Default empirical calibration factors
# WARNING: These are derived from personality/clinical instruments.
# Domain transfer to organizational surveys is NOT validated.
DEFAULT_CALIBRATION_FACTORS = {
    "meta": {
        "source": "Aggregated from Argyle et al. (2023), uq-llm-survey-simulation",
        "last_updated": "2026-01",
        "warning": "Factors derived from personality/clinical instruments. Domain transfer unvalidated."
    },
    "default_factor": 0.88,
    "default_ci_widening": 0.08,
    "domain_factors": {
        "personality": {
            "factor": 0.87,
            "ci_widening": 0.06,
            "basis": "BFI-44, NEO-FFI synthetic vs published α",
            "validated": True
        },
        "clinical": {
            "factor": 0.91,
            "ci_widening": 0.05,
            "basis": "PHQ-9, GAD-7 synthetic vs published α",
            "validated": True
        },
        "educational": {
            "factor": 0.85,
            "ci_widening": 0.07,
            "basis": "MSLQ synthetic vs published α",
            "validated": True
        },
        "organizational": {
            "factor": 0.88,
            "ci_widening": 0.10,
            "basis": "EXTRAPOLATED - no direct validation",
            "validated": False
        },
        "general": {
            "factor": 0.88,
            "ci_widening": 0.08,
            "basis": "Default average across validated domains",
            "validated": False
        }
    },
    "reference_instruments": {
        "BFI-44": {"published_alpha_range": [0.79, 0.88], "source": "John et al., 1991"},
        "PHQ-9": {"published_alpha": 0.89, "source": "Kroenke et al., 2001"},
        "GAD-7": {"published_alpha": 0.92, "source": "Spitzer et al., 2006"},
        "MSLQ": {"published_alpha_range": [0.74, 0.93], "source": "Pintrich et al., 1991"}
    }
}


class Calibrator:
    """
    Apply empirical calibration factors to synthetic psychometric estimates.
    
    Synthetic (LLM-generated) responses systematically differ from human responses:
    - Higher inter-item correlations (semantic over-coherence)
    - Reduced response variance
    - Inflated reliability estimates
    
    Calibration factors attempt to correct for these biases, but:
    - Factors are derived from limited published comparisons
    - Domain transfer (e.g., personality → organizational) is NOT validated
    - All calibrated estimates should be treated as PRELIMINARY
    
    No calibration can substitute for actual human pilot data.
    """
    
    def __init__(
        self,
        factors_path: Optional[str] = None,
        factors_dict: Optional[dict] = None,
    ):
        """
        Initialize calibrator.
        
        Args:
            factors_path: Path to JSON file with calibration factors.
            factors_dict: Dictionary of calibration factors (takes precedence over file).
        """
        if factors_dict is not None:
            self.factors = factors_dict
        elif factors_path is not None:
            path = Path(factors_path)
            if path.exists():
                with open(path) as f:
                    self.factors = json.load(f)
            else:
                print(f"Warning: Calibration file not found at {factors_path}. Using defaults.")
                self.factors = DEFAULT_CALIBRATION_FACTORS
        else:
            self.factors = DEFAULT_CALIBRATION_FACTORS
    
    def calibrate(
        self,
        raw_alpha: float,
        raw_ci: tuple[float, float],
        domain: str = "general",
    ) -> CalibrationResult:
        """
        Apply calibration to a raw alpha estimate.
        
        Args:
            raw_alpha: Raw Cronbach's alpha from synthetic data.
            raw_ci: Raw confidence interval (lower, upper).
            domain: Domain of the survey instrument.
                   Options: "personality", "clinical", "educational",
                           "organizational", "general"
        
        Returns:
            CalibrationResult with calibrated values and confidence level.
        """
        warnings = []
        
        # Get domain-specific factors or default
        domain_factors = self.factors.get("domain_factors", {})
        
        if domain in domain_factors:
            factor_data = domain_factors[domain]
            factor = factor_data.get("factor", self.factors.get("default_factor", 0.88))
            ci_widening = factor_data.get("ci_widening", self.factors.get("default_ci_widening", 0.08))
            validated = factor_data.get("validated", False)
            basis = factor_data.get("basis", "Unknown")
            
            if not validated:
                warnings.append(
                    f"Domain '{domain}' uses EXTRAPOLATED calibration. "
                    "Not empirically validated for this domain."
                )
            
            if "EXTRAPOLATED" in basis:
                warnings.append(f"Calibration basis: {basis}")
        else:
            factor = self.factors.get("default_factor", 0.88)
            ci_widening = self.factors.get("default_ci_widening", 0.08)
            warnings.append(
                f"Unknown domain '{domain}'. Using default calibration factor ({factor})."
            )
        
        # Apply calibration
        calibrated_alpha = raw_alpha * factor
        
        # Widen confidence interval to reflect calibration uncertainty
        raw_width = raw_ci[1] - raw_ci[0]
        new_width = raw_width + ci_widening
        
        calibrated_ci = (
            max(0, calibrated_alpha - new_width / 2),
            min(1, calibrated_alpha + new_width / 2),
        )
        
        # Assign confidence level
        # No "HIGH" level for synthetic data - always require human validation
        if 0.85 <= factor <= 0.92 and domain in domain_factors and domain_factors[domain].get("validated", False):
            confidence = "MODERATE"
        else:
            confidence = "LOW"
            if confidence == "LOW" and "Confidence level LOW" not in str(warnings):
                warnings.append("Confidence level LOW due to calibration uncertainty.")
        
        # Additional checks
        if calibrated_alpha < 0.60:
            warnings.append(
                f"Calibrated α = {calibrated_alpha:.3f} < 0.60: "
                "scale may have poor reliability"
            )
        elif calibrated_alpha < 0.70:
            warnings.append(
                f"Calibrated α = {calibrated_alpha:.3f} < 0.70: "
                "marginal reliability - consider revisions"
            )
        
        if factor < 0.80:
            warnings.append(
                f"Calibration factor ({factor}) < 0.80: "
                "suggests significant synthetic/human mismatch"
            )
        elif factor > 0.95:
            warnings.append(
                f"Calibration factor ({factor}) > 0.95: "
                "unusually small correction - verify calibration source"
            )
        
        return CalibrationResult(
            raw_alpha=raw_alpha,
            calibration_factor=factor,
            calibrated_alpha=calibrated_alpha,
            raw_ci=raw_ci,
            calibrated_ci=calibrated_ci,
            confidence_level=confidence,
            domain=domain,
            calibration_source=self.factors.get("meta", {}).get("source", "Unknown"),
            warnings=warnings,
        )
    
    def get_reference_alpha(self, instrument: str) -> Optional[dict]:
        """
        Get published alpha values for reference instruments.
        
        Useful for validating calibration against known benchmarks.
        """
        refs = self.factors.get("reference_instruments", {})
        return refs.get(instrument)
    
    def list_domains(self) -> list[str]:
        """List available calibration domains."""
        return list(self.factors.get("domain_factors", {}).keys())
    
    def get_domain_info(self, domain: str) -> Optional[dict]:
        """Get calibration info for a specific domain."""
        return self.factors.get("domain_factors", {}).get(domain)


def save_calibration_factors(factors: dict, path: str) -> None:
    """Save calibration factors to JSON file."""
    with open(path, "w") as f:
        json.dump(factors, f, indent=2)


def create_default_calibration_file(path: str) -> None:
    """Create default calibration factors file."""
    save_calibration_factors(DEFAULT_CALIBRATION_FACTORS, path)

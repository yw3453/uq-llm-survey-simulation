"""Report generation for survey validation."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional
import pandas as pd

from ..models.survey import Survey
from ..models.report import (
    ValidationReport,
    ReliabilityReport,
    FactorReport,
    ItemDiagnosticsReport,
    CalibrationReport,
    MANDATORY_DISCLAIMER,
)
from ..generation.responses import GenerationResult
from ..psychometrics.reliability import ReliabilityCalculator, ReliabilityResult
from ..psychometrics.factor_analysis import FactorAnalyzer, FactorAnalysisResult
from ..psychometrics.item_diagnostics import ItemDiagnosticsCalculator, ItemDiagnosticsResult
from ..psychometrics.calibration import Calibrator, CalibrationResult


class ReportGenerator:
    """
    Generate comprehensive validation reports from survey responses.
    
    Orchestrates all analysis components and produces structured output
    with appropriate warnings and disclaimers.
    """
    
    def __init__(
        self,
        calibration_path: Optional[str] = None,
        run_factor_analysis: bool = True,
    ):
        """
        Initialize report generator.
        
        Args:
            calibration_path: Path to calibration factors JSON.
            run_factor_analysis: Whether to run factor analysis.
                               Can be disabled for speed or if not needed.
        """
        self.reliability_calc = ReliabilityCalculator()
        self.item_diag_calc = ItemDiagnosticsCalculator()
        self.calibrator = Calibrator(factors_path=calibration_path)
        self.run_factor_analysis = run_factor_analysis
        
        if run_factor_analysis:
            try:
                self.factor_analyzer = FactorAnalyzer()
            except ImportError:
                self.factor_analyzer = None
                self.run_factor_analysis = False
    
    def generate(
        self,
        survey: Survey,
        responses: pd.DataFrame,
        generation_metadata: Optional[dict] = None,
    ) -> ValidationReport:
        """
        Generate a complete validation report.
        
        Args:
            survey: Survey instrument being validated.
            responses: Response matrix (n_respondents x n_items).
            generation_metadata: Optional metadata from response generation.
        
        Returns:
            ValidationReport with all analysis results.
        """
        all_warnings = []
        
        # Add top-level warning about synthetic data
        all_warnings.append(
            "All metrics computed from SYNTHETIC (LLM-generated) data. "
            "Results are preliminary estimates only."
        )
        
        # Compute reliability
        reliability_result = self.reliability_calc.compute(responses)
        reliability_report = self._build_reliability_report(reliability_result)
        all_warnings.extend(reliability_result.warnings)
        
        # Apply calibration
        calibration_result = self.calibrator.calibrate(
            raw_alpha=reliability_result.cronbach_alpha,
            raw_ci=(reliability_result.alpha_ci_lower, reliability_result.alpha_ci_upper),
            domain=survey.domain,
        )
        calibration_report = self._build_calibration_report(calibration_result)
        all_warnings.extend(calibration_result.warnings)
        
        # Item diagnostics
        item_diag_result = self.item_diag_calc.analyze(
            responses,
            item_total_corrs=reliability_result.item_total_correlations,
            alpha_if_deleted=reliability_result.alpha_if_deleted,
            current_alpha=reliability_result.cronbach_alpha,
        )
        item_diag_report = self._build_item_diagnostics_report(item_diag_result)
        all_warnings.extend(item_diag_result.warnings)
        
        # Factor analysis (if enabled)
        if self.run_factor_analysis and self.factor_analyzer:
            try:
                factor_result = self.factor_analyzer.analyze(responses)
                factor_report = self._build_factor_report(factor_result)
                all_warnings.extend(factor_result.warnings)
            except Exception as e:
                factor_report = FactorReport(
                    warnings=[f"Factor analysis failed: {str(e)}"]
                )
                all_warnings.append(f"Factor analysis failed: {str(e)}")
        else:
            factor_report = FactorReport(
                warnings=["Factor analysis not performed"]
            )
        
        # Build final report
        report = ValidationReport(
            survey_id=survey.survey_id,
            timestamp=datetime.now().isoformat(),
            status="completed",
            reliability=reliability_report,
            factor_structure=factor_report,
            item_diagnostics=item_diag_report,
            calibration=calibration_report,
            warnings=list(set(all_warnings)),  # Deduplicate
            mandatory_disclaimer=MANDATORY_DISCLAIMER,
            generation_metadata=generation_metadata or {},
        )
        
        return report
    
    def generate_from_result(
        self,
        survey: Survey,
        result: GenerationResult,
    ) -> ValidationReport:
        """
        Generate report directly from GenerationResult.
        
        Convenience method that extracts responses and metadata.
        """
        return self.generate(
            survey=survey,
            responses=result.responses,
            generation_metadata=result.metadata,
        )
    
    def _build_reliability_report(self, result: ReliabilityResult) -> ReliabilityReport:
        """Convert ReliabilityResult to ReliabilityReport."""
        return ReliabilityReport(
            data_source="SYNTHETIC",
            raw_cronbach_alpha=result.cronbach_alpha,
            raw_alpha_ci_lower=result.alpha_ci_lower,
            raw_alpha_ci_upper=result.alpha_ci_upper,
            mcdonald_omega=result.mcdonald_omega,
            n_items=result.n_items,
            n_respondents=result.n_respondents,
            warnings=result.warnings,
        )
    
    def _build_calibration_report(self, result: CalibrationResult) -> CalibrationReport:
        """Convert CalibrationResult to CalibrationReport."""
        return CalibrationReport(
            calibration_factor=result.calibration_factor,
            calibration_domain=result.domain,
            calibrated_alpha=result.calibrated_alpha,
            calibrated_ci_lower=result.calibrated_ci[0],
            calibrated_ci_upper=result.calibrated_ci[1],
            confidence_level=result.confidence_level,
            calibration_source=result.calibration_source,
            warnings=result.warnings,
        )
    
    def _build_item_diagnostics_report(
        self, result: ItemDiagnosticsResult
    ) -> ItemDiagnosticsReport:
        """Convert ItemDiagnosticsResult to ItemDiagnosticsReport."""
        return ItemDiagnosticsReport(
            item_total_correlations=result.item_total_correlations,
            alpha_if_deleted=result.alpha_if_deleted,
            item_means=result.item_means,
            item_std_devs=result.item_std_devs,
            flagged_items=result.flagged_items,
            warnings=result.warnings,
        )
    
    def _build_factor_report(self, result: FactorAnalysisResult) -> FactorReport:
        """Convert FactorAnalysisResult to FactorReport."""
        return FactorReport(
            n_factors_extracted=result.n_factors_extracted,
            n_factors_recommended=result.n_factors_recommended,
            total_variance_explained=result.total_variance_explained,
            factor_loadings=result.factor_loadings,
            eigenvalues=result.eigenvalues,
            kmo_value=result.kmo_value,
            bartlett_p_value=result.bartlett_p_value,
            warnings=result.warnings,
        )
    
    def save_report(
        self,
        report: ValidationReport,
        path: str,
        format: str = "json",
    ) -> None:
        """
        Save report to file.
        
        Args:
            report: ValidationReport to save.
            path: Output file path.
            format: Output format ("json" or "text").
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            with open(path, "w") as f:
                json.dump(report.to_dict(), f, indent=2)
        elif format == "text":
            with open(path, "w") as f:
                f.write(report.summary())
        else:
            raise ValueError(f"Unknown format: {format}. Use 'json' or 'text'.")
    
    @staticmethod
    def load_report(path: str) -> ValidationReport:
        """
        Load a validation report from JSON file.
        
        Note: This creates a new ValidationReport but not all nested
        objects will be fully reconstructed.
        """
        with open(path) as f:
            data = json.load(f)
        
        # Reconstruct report from dict
        # This is a simplified reconstruction
        report = ValidationReport(
            survey_id=data["survey_id"],
            timestamp=data["timestamp"],
            status=data.get("status", "loaded"),
        )
        
        # Reconstruct reliability
        rel_data = data.get("reliability", {})
        report.reliability = ReliabilityReport(
            data_source=rel_data.get("data_source", "SYNTHETIC"),
            raw_cronbach_alpha=rel_data.get("raw_cronbach_alpha", 0),
            raw_alpha_ci_lower=rel_data.get("raw_alpha_ci", [0, 0])[0],
            raw_alpha_ci_upper=rel_data.get("raw_alpha_ci", [0, 0])[1],
            mcdonald_omega=rel_data.get("mcdonald_omega"),
            n_items=rel_data.get("n_items", 0),
            n_respondents=rel_data.get("n_respondents", 0),
            warnings=rel_data.get("warnings", []),
        )
        
        # Reconstruct calibration
        cal_data = data.get("calibration", {})
        cal_ci = cal_data.get("calibrated_alpha_ci", [0, 0])
        report.calibration = CalibrationReport(
            calibration_factor=cal_data.get("calibration_factor", 1.0),
            calibration_domain=cal_data.get("calibration_domain", "general"),
            calibrated_alpha=cal_data.get("calibrated_alpha", 0),
            calibrated_ci_lower=cal_ci[0] if cal_ci else 0,
            calibrated_ci_upper=cal_ci[1] if cal_ci else 0,
            confidence_level=cal_data.get("confidence_level", "LOW"),
            calibration_source=cal_data.get("calibration_source", "Unknown"),
            warnings=cal_data.get("warnings", []),
        )
        
        report.warnings = data.get("warnings", [])
        report.mandatory_disclaimer = data.get("mandatory_disclaimer", MANDATORY_DISCLAIMER)
        report.generation_metadata = data.get("generation_metadata", {})
        
        return report

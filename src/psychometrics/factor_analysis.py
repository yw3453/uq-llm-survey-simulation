"""Factor analysis for survey validation."""

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass, field

try:
    from factor_analyzer import FactorAnalyzer as FA
    from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
    HAS_FACTOR_ANALYZER = True
except ImportError:
    HAS_FACTOR_ANALYZER = False


@dataclass
class FactorAnalysisResult:
    """Results from factor analysis."""
    
    n_factors_extracted: int = 0
    n_factors_recommended: int = 0
    total_variance_explained: float = 0.0
    factor_loadings: dict[str, list[float]] = field(default_factory=dict)
    eigenvalues: list[float] = field(default_factory=list)
    kmo_value: Optional[float] = None
    bartlett_chi_square: Optional[float] = None
    bartlett_p_value: Optional[float] = None
    communalities: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class FactorAnalyzer:
    """
    Perform exploratory factor analysis (EFA) on survey responses.
    
    WARNING: LLM-generated responses exhibit artificially high inter-item
    correlations due to semantic over-coherence. Factor analysis results
    will likely show:
    - Fewer factors than expected
    - Higher loadings than human data
    - Cleaner factor structure
    
    Do NOT use for final factor validation.
    """
    
    def __init__(
        self,
        rotation: str = "varimax",
        extraction: str = "minres",
    ):
        """
        Initialize factor analyzer.
        
        Args:
            rotation: Rotation method. Options: "varimax", "promax", "oblimin", None.
            extraction: Extraction method. Options: "minres", "ml", "principal".
        """
        if not HAS_FACTOR_ANALYZER:
            raise ImportError(
                "factor_analyzer package not installed. "
                "Install with: pip install factor-analyzer"
            )
        
        self.rotation = rotation
        self.extraction = extraction
    
    def analyze(
        self,
        responses: pd.DataFrame,
        n_factors: Optional[int] = None,
        max_factors: int = 10,
    ) -> FactorAnalysisResult:
        """
        Perform exploratory factor analysis.
        
        Args:
            responses: Response matrix (n_respondents x n_items).
            n_factors: Number of factors to extract. If None, uses parallel analysis.
            max_factors: Maximum factors to consider in parallel analysis.
        
        Returns:
            FactorAnalysisResult with loadings, eigenvalues, and diagnostics.
        """
        warnings = []
        n_items = responses.shape[1]
        n_resp = responses.shape[0]
        
        # Add synthetic data warning
        warnings.append(
            "CAUTION: Factor structure may be artificially coherent due to LLM over-coherence. "
            "Factor counts will likely be UNDERESTIMATED vs human data."
        )
        
        # Check sample size
        if n_resp < 5 * n_items:
            warnings.append(
                f"Sample size ({n_resp}) < 5× items ({n_items}). "
                "Factor analysis results may be unstable."
            )
        
        # Handle missing values
        responses_clean = responses.dropna()
        if len(responses_clean) < len(responses):
            warnings.append(f"Dropped {len(responses) - len(responses_clean)} rows with missing values")
        
        # Compute KMO and Bartlett's test
        kmo_value, bartlett_chi, bartlett_p = self._check_factorability(responses_clean, warnings)
        
        # Determine number of factors
        if n_factors is None:
            n_factors_recommended = self._parallel_analysis(
                responses_clean, max_factors, warnings
            )
            n_factors = max(1, n_factors_recommended)
        else:
            n_factors_recommended = n_factors
        
        # Ensure we don't extract more factors than items
        n_factors = min(n_factors, n_items - 1)
        
        # Perform factor analysis
        try:
            fa = FA(
                n_factors=n_factors,
                rotation=self.rotation,
                method=self.extraction,
            )
            fa.fit(responses_clean)
            
            # Extract results
            loadings = fa.loadings_
            eigenvalues = fa.get_eigenvalues()[0]  # Original eigenvalues
            variance_explained = fa.get_factor_variance()
            communalities = fa.get_communalities()
            
            # Build loadings dict
            loadings_dict = {}
            for i, col in enumerate(responses_clean.columns):
                loadings_dict[col] = loadings[i].tolist()
            
            # Build communalities dict
            communalities_dict = {
                col: float(communalities[i])
                for i, col in enumerate(responses_clean.columns)
            }
            
            # Total variance explained
            total_var = float(variance_explained[1].sum())  # Proportion of variance
            
            # Warn about high loadings
            max_loading = np.abs(loadings).max()
            if max_loading > 0.85:
                warnings.append(
                    f"Very high factor loading ({max_loading:.3f}) detected. "
                    "This is common with synthetic data due to over-coherence."
                )
            
        except Exception as e:
            warnings.append(f"Factor analysis failed: {str(e)}")
            return FactorAnalysisResult(
                n_factors_extracted=0,
                n_factors_recommended=n_factors_recommended,
                kmo_value=kmo_value,
                bartlett_chi_square=bartlett_chi,
                bartlett_p_value=bartlett_p,
                warnings=warnings,
            )
        
        return FactorAnalysisResult(
            n_factors_extracted=n_factors,
            n_factors_recommended=n_factors_recommended,
            total_variance_explained=total_var,
            factor_loadings=loadings_dict,
            eigenvalues=eigenvalues[:max_factors].tolist(),
            kmo_value=kmo_value,
            bartlett_chi_square=bartlett_chi,
            bartlett_p_value=bartlett_p,
            communalities=communalities_dict,
            warnings=warnings,
        )
    
    def _check_factorability(
        self, data: pd.DataFrame, warnings: list
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """Check if data is suitable for factor analysis."""
        try:
            # KMO test
            kmo_all, kmo_model = calculate_kmo(data)
            kmo_value = float(kmo_model)
            
            if kmo_value < 0.6:
                warnings.append(
                    f"KMO = {kmo_value:.3f} < 0.6: data may not be suitable for factor analysis"
                )
            elif kmo_value < 0.7:
                warnings.append(f"KMO = {kmo_value:.3f}: mediocre sampling adequacy")
            
            # Bartlett's test
            chi_square, p_value = calculate_bartlett_sphericity(data)
            bartlett_chi = float(chi_square)
            bartlett_p = float(p_value)
            
            if p_value > 0.05:
                warnings.append(
                    f"Bartlett's test p={p_value:.4f} > 0.05: "
                    "correlation matrix may not differ from identity"
                )
            
            return kmo_value, bartlett_chi, bartlett_p
            
        except Exception as e:
            warnings.append(f"Could not compute factorability tests: {str(e)}")
            return None, None, None
    
    def _parallel_analysis(
        self, data: pd.DataFrame, max_factors: int, warnings: list
    ) -> int:
        """
        Determine number of factors using parallel analysis.
        
        Compares actual eigenvalues to eigenvalues from random data.
        """
        try:
            n_items = data.shape[1]
            n_resp = data.shape[0]
            
            # Get actual eigenvalues
            fa = FA(n_factors=1, method=self.extraction)
            fa.fit(data)
            actual_eigenvalues = fa.get_eigenvalues()[0]
            
            # Generate random eigenvalues (Monte Carlo)
            n_iterations = 100
            random_eigenvalues = np.zeros((n_iterations, n_items))
            
            for i in range(n_iterations):
                random_data = np.random.normal(size=(n_resp, n_items))
                random_df = pd.DataFrame(random_data, columns=data.columns)
                fa_random = FA(n_factors=1, method=self.extraction)
                fa_random.fit(random_df)
                random_eigenvalues[i] = fa_random.get_eigenvalues()[0]
            
            # 95th percentile of random eigenvalues
            threshold = np.percentile(random_eigenvalues, 95, axis=0)
            
            # Count factors where actual > threshold
            n_factors = 0
            for i in range(min(max_factors, n_items)):
                if actual_eigenvalues[i] > threshold[i]:
                    n_factors += 1
                else:
                    break
            
            return max(1, n_factors)
            
        except Exception as e:
            warnings.append(f"Parallel analysis failed: {str(e)}. Using Kaiser criterion.")
            # Fall back to Kaiser criterion (eigenvalue > 1)
            try:
                fa = FA(n_factors=1, method=self.extraction)
                fa.fit(data)
                eigenvalues = fa.get_eigenvalues()[0]
                return max(1, int(np.sum(eigenvalues > 1)))
            except:
                return 1
    
    def get_factor_scores(
        self, responses: pd.DataFrame, n_factors: int
    ) -> pd.DataFrame:
        """
        Compute factor scores for each respondent.
        
        Args:
            responses: Response matrix.
            n_factors: Number of factors.
        
        Returns:
            DataFrame with factor scores (n_respondents x n_factors).
        """
        fa = FA(n_factors=n_factors, rotation=self.rotation, method=self.extraction)
        fa.fit(responses)
        scores = fa.transform(responses)
        
        columns = [f"Factor_{i+1}" for i in range(n_factors)]
        return pd.DataFrame(scores, index=responses.index, columns=columns)

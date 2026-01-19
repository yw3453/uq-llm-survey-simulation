"""Reliability metrics computation."""

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass, field

# Try to import pingouin, fall back to manual calculation
try:
    import pingouin as pg
    HAS_PINGOUIN = True
except ImportError:
    HAS_PINGOUIN = False


@dataclass
class ReliabilityResult:
    """Results from reliability analysis."""
    
    cronbach_alpha: float
    alpha_ci_lower: float
    alpha_ci_upper: float
    mcdonald_omega: Optional[float] = None
    item_total_correlations: dict[str, float] = field(default_factory=dict)
    alpha_if_deleted: dict[str, float] = field(default_factory=dict)
    n_items: int = 0
    n_respondents: int = 0
    warnings: list[str] = field(default_factory=list)


class ReliabilityCalculator:
    """
    Compute reliability metrics from response matrix.
    
    Implements Cronbach's alpha with 95% CI and McDonald's omega.
    """
    
    def __init__(self, ci_level: float = 0.95):
        """
        Initialize calculator.
        
        Args:
            ci_level: Confidence level for alpha CI. Default 0.95.
        """
        self.ci_level = ci_level
    
    def compute(self, responses: pd.DataFrame) -> ReliabilityResult:
        """
        Compute reliability metrics.
        
        Args:
            responses: DataFrame with shape (n_respondents, n_items).
                      Column names are item IDs.
        
        Returns:
            ReliabilityResult with computed metrics.
        """
        warnings = []
        n_items = responses.shape[1]
        n_resp = responses.shape[0]
        
        # Validate inputs
        if n_items < 2:
            warnings.append("Cannot compute reliability with fewer than 2 items")
            return ReliabilityResult(
                cronbach_alpha=np.nan,
                alpha_ci_lower=np.nan,
                alpha_ci_upper=np.nan,
                n_items=n_items,
                n_respondents=n_resp,
                warnings=warnings,
            )
        
        if n_items < 3:
            warnings.append("< 3 items: reliability estimates unstable")
        
        if n_resp < 30:
            warnings.append(f"n={n_resp}: sample too small for reliable estimates (recommend n≥100)")
        elif n_resp < 100:
            warnings.append(f"n={n_resp}: consider larger sample for stable estimates")
        
        # Handle missing values
        responses_clean = responses.dropna()
        if len(responses_clean) < len(responses):
            n_dropped = len(responses) - len(responses_clean)
            warnings.append(f"Dropped {n_dropped} rows with missing values")
            n_resp = len(responses_clean)
        
        # Compute Cronbach's alpha
        if HAS_PINGOUIN:
            alpha, ci = pg.cronbach_alpha(data=responses_clean, ci=self.ci_level)
            alpha_ci_lower, alpha_ci_upper = ci
        else:
            alpha = self._compute_alpha_manual(responses_clean)
            alpha_ci_lower, alpha_ci_upper = self._compute_alpha_ci_manual(
                alpha, n_items, n_resp, self.ci_level
            )
        
        # Item-total correlations (corrected)
        item_total = self._compute_item_total_correlations(responses_clean)
        
        # Alpha if deleted
        alpha_deleted = self._compute_alpha_if_deleted(responses_clean)
        
        # Flag problematic items
        for item, corr in item_total.items():
            if corr < 0.30:
                warnings.append(f"Item '{item}' has low item-total correlation ({corr:.3f} < 0.30)")
            if corr < 0:
                warnings.append(f"Item '{item}' has NEGATIVE item-total correlation - check for reverse coding")
        
        for item, new_alpha in alpha_deleted.items():
            if new_alpha > alpha + 0.05:
                warnings.append(
                    f"Removing '{item}' would increase α by {new_alpha - alpha:.3f}"
                )
        
        if alpha > 0.95:
            warnings.append("α > 0.95: possible item redundancy or over-coherence (common with synthetic data)")
        
        # Compute McDonald's omega
        omega = self._compute_omega(responses_clean, warnings)
        
        return ReliabilityResult(
            cronbach_alpha=float(alpha),
            alpha_ci_lower=float(alpha_ci_lower),
            alpha_ci_upper=float(alpha_ci_upper),
            mcdonald_omega=omega,
            item_total_correlations=item_total,
            alpha_if_deleted=alpha_deleted,
            n_items=n_items,
            n_respondents=n_resp,
            warnings=warnings,
        )
    
    def _compute_alpha_manual(self, data: pd.DataFrame) -> float:
        """Compute Cronbach's alpha without pingouin."""
        n_items = data.shape[1]
        item_vars = data.var(ddof=1)
        total_var = data.sum(axis=1).var(ddof=1)
        
        alpha = (n_items / (n_items - 1)) * (1 - item_vars.sum() / total_var)
        return alpha
    
    def _compute_alpha_ci_manual(
        self, alpha: float, n_items: int, n_resp: int, ci_level: float
    ) -> tuple[float, float]:
        """Compute approximate CI for alpha using Feldt's formula."""
        from scipy.stats import f as f_dist
        
        df1 = n_resp - 1
        df2 = (n_resp - 1) * (n_items - 1)
        
        f_alpha = 1 - alpha
        f_lower = f_dist.ppf((1 - ci_level) / 2, df1, df2)
        f_upper = f_dist.ppf((1 + ci_level) / 2, df1, df2)
        
        alpha_lower = 1 - f_alpha * f_upper
        alpha_upper = 1 - f_alpha * f_lower
        
        return max(0, alpha_lower), min(1, alpha_upper)
    
    def _compute_item_total_correlations(self, data: pd.DataFrame) -> dict[str, float]:
        """Compute corrected item-total correlations."""
        total = data.sum(axis=1)
        correlations = {}
        
        for col in data.columns:
            # Corrected: correlate item with total minus that item
            corrected_total = total - data[col]
            corr = data[col].corr(corrected_total)
            correlations[col] = float(corr) if not np.isnan(corr) else 0.0
        
        return correlations
    
    def _compute_alpha_if_deleted(self, data: pd.DataFrame) -> dict[str, float]:
        """Compute alpha if each item is deleted."""
        alpha_deleted = {}
        
        for col in data.columns:
            subset = data.drop(columns=[col])
            if subset.shape[1] >= 2:
                if HAS_PINGOUIN:
                    alpha, _ = pg.cronbach_alpha(data=subset)
                else:
                    alpha = self._compute_alpha_manual(subset)
                alpha_deleted[col] = float(alpha)
            else:
                alpha_deleted[col] = np.nan
        
        return alpha_deleted
    
    def _compute_omega(self, data: pd.DataFrame, warnings: list) -> Optional[float]:
        """
        Compute McDonald's omega (hierarchical).
        
        Uses single-factor model: ω = (Σλ)² / [(Σλ)² + Σ(1-λ²)]
        """
        try:
            from factor_analyzer import FactorAnalyzer as FA
            
            # Fit single-factor model
            fa = FA(n_factors=1, rotation=None)
            fa.fit(data)
            
            loadings = fa.loadings_.flatten()
            uniquenesses = fa.get_uniquenesses()
            
            sum_loadings = np.sum(loadings)
            sum_uniquenesses = np.sum(uniquenesses)
            
            omega = (sum_loadings ** 2) / (sum_loadings ** 2 + sum_uniquenesses)
            return float(omega)
            
        except ImportError:
            warnings.append("factor_analyzer not installed - cannot compute ω")
            return None
        except Exception as e:
            warnings.append(f"Could not compute ω: {str(e)}")
            return None
    
    def compute_split_half(
        self, data: pd.DataFrame, method: str = "odd_even"
    ) -> tuple[float, float]:
        """
        Compute split-half reliability with Spearman-Brown correction.
        
        Args:
            data: Response matrix.
            method: "odd_even" or "first_last".
        
        Returns:
            Tuple of (raw_correlation, spearman_brown_corrected).
        """
        if method == "odd_even":
            cols = list(data.columns)
            half1 = data.iloc[:, ::2]  # Odd indices
            half2 = data.iloc[:, 1::2]  # Even indices
        else:  # first_last
            mid = len(data.columns) // 2
            half1 = data.iloc[:, :mid]
            half2 = data.iloc[:, mid:]
        
        # Sum scores for each half
        sum1 = half1.sum(axis=1)
        sum2 = half2.sum(axis=1)
        
        # Raw correlation
        raw_r = sum1.corr(sum2)
        
        # Spearman-Brown correction
        sb_corrected = (2 * raw_r) / (1 + raw_r)
        
        return float(raw_r), float(sb_corrected)

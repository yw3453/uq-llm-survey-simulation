"""Item-level diagnostic metrics."""

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class ItemDiagnosticsResult:
    """Results from item diagnostics."""
    
    item_means: dict[str, float] = field(default_factory=dict)
    item_std_devs: dict[str, float] = field(default_factory=dict)
    item_total_correlations: dict[str, float] = field(default_factory=dict)
    alpha_if_deleted: dict[str, float] = field(default_factory=dict)
    inter_item_correlations: pd.DataFrame = field(default_factory=pd.DataFrame)
    flagged_items: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class ItemDiagnosticsCalculator:
    """
    Compute item-level diagnostics for survey validation.
    
    Analyzes individual items to identify problematic questions
    that may reduce scale reliability or validity.
    """
    
    def __init__(
        self,
        min_item_total_corr: float = 0.30,
        max_alpha_increase: float = 0.05,
        min_std_dev: float = 0.50,
        max_inter_item_corr: float = 0.85,
    ):
        """
        Initialize diagnostics calculator.
        
        Args:
            min_item_total_corr: Minimum acceptable item-total correlation.
            max_alpha_increase: Maximum α increase from deletion before flagging.
            min_std_dev: Minimum acceptable item standard deviation.
            max_inter_item_corr: Maximum inter-item correlation before flagging redundancy.
        """
        self.min_item_total_corr = min_item_total_corr
        self.max_alpha_increase = max_alpha_increase
        self.min_std_dev = min_std_dev
        self.max_inter_item_corr = max_inter_item_corr
    
    def analyze(
        self,
        responses: pd.DataFrame,
        item_total_corrs: Optional[dict[str, float]] = None,
        alpha_if_deleted: Optional[dict[str, float]] = None,
        current_alpha: Optional[float] = None,
    ) -> ItemDiagnosticsResult:
        """
        Perform item diagnostics.
        
        Args:
            responses: Response matrix (n_respondents x n_items).
            item_total_corrs: Pre-computed item-total correlations.
            alpha_if_deleted: Pre-computed alpha-if-deleted values.
            current_alpha: Current Cronbach's alpha for the scale.
        
        Returns:
            ItemDiagnosticsResult with diagnostics and flagged items.
        """
        warnings = []
        flagged_items = []
        
        # Basic descriptives
        item_means = {col: float(responses[col].mean()) for col in responses.columns}
        item_std_devs = {col: float(responses[col].std(ddof=1)) for col in responses.columns}
        
        # Compute item-total correlations if not provided
        if item_total_corrs is None:
            item_total_corrs = self._compute_item_total_correlations(responses)
        
        # Compute alpha-if-deleted if not provided
        if alpha_if_deleted is None and current_alpha is not None:
            alpha_if_deleted = self._compute_alpha_if_deleted(responses)
        elif alpha_if_deleted is None:
            alpha_if_deleted = {}
        
        # Compute inter-item correlation matrix
        inter_item_corrs = responses.corr()
        
        # Flag problematic items
        for item in responses.columns:
            issues = []
            
            # Check item-total correlation
            itc = item_total_corrs.get(item, 0)
            if itc < self.min_item_total_corr:
                issues.append(f"Low item-total correlation: {itc:.3f} < {self.min_item_total_corr}")
            if itc < 0:
                issues.append(f"NEGATIVE item-total correlation: {itc:.3f} (check reverse coding)")
            
            # Check alpha-if-deleted
            if current_alpha is not None and item in alpha_if_deleted:
                alpha_increase = alpha_if_deleted[item] - current_alpha
                if alpha_increase > self.max_alpha_increase:
                    issues.append(
                        f"Removing would increase α by {alpha_increase:.3f}"
                    )
            
            # Check standard deviation
            std = item_std_devs.get(item, 0)
            if std < self.min_std_dev:
                issues.append(f"Low variance: SD={std:.3f} < {self.min_std_dev}")
            
            # Check for ceiling/floor effects
            mean = item_means.get(item, 0)
            # Assuming 1-5 scale
            if mean > 4.5:
                issues.append(f"Potential ceiling effect: mean={mean:.2f}")
            elif mean < 1.5:
                issues.append(f"Potential floor effect: mean={mean:.2f}")
            
            if issues:
                flagged_items.append({
                    "id": item,
                    "issues": issues,
                    "item_total_corr": itc,
                    "std_dev": std,
                    "mean": mean,
                })
        
        # Check for redundant items (high inter-item correlations)
        redundant_pairs = self._find_redundant_pairs(inter_item_corrs)
        if redundant_pairs:
            for item1, item2, corr in redundant_pairs:
                warnings.append(
                    f"High inter-item correlation: {item1} & {item2} (r={corr:.3f}). "
                    "May indicate redundancy."
                )
        
        # Add warning about synthetic data
        avg_inter_item = inter_item_corrs.values[np.triu_indices_from(inter_item_corrs.values, k=1)].mean()
        if avg_inter_item > 0.5:
            warnings.append(
                f"High average inter-item correlation ({avg_inter_item:.3f}). "
                "This is expected with synthetic data due to LLM over-coherence."
            )
        
        return ItemDiagnosticsResult(
            item_means=item_means,
            item_std_devs=item_std_devs,
            item_total_correlations=item_total_corrs,
            alpha_if_deleted=alpha_if_deleted,
            inter_item_correlations=inter_item_corrs,
            flagged_items=flagged_items,
            warnings=warnings,
        )
    
    def _compute_item_total_correlations(self, data: pd.DataFrame) -> dict[str, float]:
        """Compute corrected item-total correlations."""
        total = data.sum(axis=1)
        correlations = {}
        
        for col in data.columns:
            corrected_total = total - data[col]
            corr = data[col].corr(corrected_total)
            correlations[col] = float(corr) if not np.isnan(corr) else 0.0
        
        return correlations
    
    def _compute_alpha_if_deleted(self, data: pd.DataFrame) -> dict[str, float]:
        """Compute alpha if each item is deleted."""
        try:
            import pingouin as pg
            has_pingouin = True
        except ImportError:
            has_pingouin = False
        
        alpha_deleted = {}
        
        for col in data.columns:
            subset = data.drop(columns=[col])
            if subset.shape[1] >= 2:
                if has_pingouin:
                    alpha, _ = pg.cronbach_alpha(data=subset)
                else:
                    alpha = self._compute_alpha_manual(subset)
                alpha_deleted[col] = float(alpha)
            else:
                alpha_deleted[col] = np.nan
        
        return alpha_deleted
    
    def _compute_alpha_manual(self, data: pd.DataFrame) -> float:
        """Compute Cronbach's alpha manually."""
        n_items = data.shape[1]
        item_vars = data.var(ddof=1)
        total_var = data.sum(axis=1).var(ddof=1)
        
        if total_var == 0:
            return 0.0
        
        alpha = (n_items / (n_items - 1)) * (1 - item_vars.sum() / total_var)
        return alpha
    
    def _find_redundant_pairs(
        self, corr_matrix: pd.DataFrame
    ) -> list[tuple[str, str, float]]:
        """Find pairs of items with very high correlations."""
        redundant = []
        items = corr_matrix.columns.tolist()
        
        for i, item1 in enumerate(items):
            for j, item2 in enumerate(items):
                if i < j:  # Upper triangle only
                    corr = corr_matrix.loc[item1, item2]
                    if abs(corr) > self.max_inter_item_corr:
                        redundant.append((item1, item2, float(corr)))
        
        return redundant
    
    def generate_item_report(self, result: ItemDiagnosticsResult) -> str:
        """Generate human-readable item report."""
        lines = ["Item Diagnostics Report", "=" * 50, ""]
        
        # Summary statistics
        lines.append("Item Statistics:")
        lines.append("-" * 30)
        lines.append(f"{'Item':<15} {'Mean':>8} {'SD':>8} {'r_it':>8}")
        lines.append("-" * 30)
        
        for item in result.item_means.keys():
            mean = result.item_means[item]
            std = result.item_std_devs.get(item, 0)
            itc = result.item_total_correlations.get(item, 0)
            lines.append(f"{item:<15} {mean:>8.2f} {std:>8.2f} {itc:>8.3f}")
        
        lines.append("")
        
        # Flagged items
        if result.flagged_items:
            lines.append("⚠ Flagged Items:")
            lines.append("-" * 30)
            for item in result.flagged_items:
                lines.append(f"\n{item['id']}:")
                for issue in item['issues']:
                    lines.append(f"  • {issue}")
        else:
            lines.append("✓ No items flagged")
        
        lines.append("")
        
        # Warnings
        if result.warnings:
            lines.append("Warnings:")
            for warning in result.warnings:
                lines.append(f"  ⚠ {warning}")
        
        return "\n".join(lines)

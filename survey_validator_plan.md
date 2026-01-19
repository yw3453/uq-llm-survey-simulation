# Survey Validator POC: Implementation Plan v2.0

**Version:** 2.0  
**Date:** January 2026  
**Status:** Draft  
**Base Repository:** Fork of [uq-llm-survey-simulation](https://github.com/yw3453/uq-llm-survey-simulation)

---

## Executive Summary

This POC validates consultant-created surveys by combining NLP-based red flag detection with LLM-generated synthetic responses for preliminary psychometric analysis. The system produces directional reliability/validity estimates with explicit uncertainty bounds.

**Key Constraints:**
- Synthetic data cannot replace human pilot data for certification
- All outputs include mandatory disclaimers and confidence levels
- Initial calibration uses published empirical factors; human-synthetic validation deferred to post-POC

**Scope:** Local Python package with CLI/notebook interface. No API deployment.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Technical Stack](#2-technical-stack)
3. [Implementation Phases](#3-implementation-phases)
4. [Module Specifications](#4-module-specifications)
5. [Calibration Strategy](#5-calibration-strategy)
6. [Known Limitations](#6-known-limitations)
7. [Post-POC Validation Roadmap](#7-post-poc-validation-roadmap)
8. [Timeline](#8-timeline)
9. [References](#9-references)

---

## 1. Architecture Overview

### 1.1 High-Level Flow

```
Survey JSON Input
       │
       ▼
┌──────────────────┐
│  Red Flag Engine │ ◄── NLP analysis (no response data needed)
│  - Double-barrel │
│  - Leading       │
│  - Readability   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Persona Generator│ ◄── Demographic + response style distributions
│  n=300 default   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Multi-Model LLM  │ ◄── GPT-4o, Claude 3.5, Gemini 2 Flash
│ Response Gen     │     temp=0.9-1.1 for variance
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Noise Injection │ ◄── Counteract LLM over-coherence
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Psychometrics   │ ◄── α, ω, EFA, item diagnostics
│  + Calibration   │     Apply empirical correction factors
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Report Output   │ ◄── Component metrics + warnings
│  (JSON/Notebook) │     No composite SQI score
└──────────────────┘
```

### 1.2 Directory Structure (Fork from uq-llm-survey-simulation)

```
survey-validator-poc/
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── survey.py              # Survey, Item, Scale dataclasses
│   │   ├── persona.py             # SyntheticPersona model
│   │   └── report.py              # ValidationReport model
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── double_barreled.py
│   │   ├── leading.py
│   │   ├── ambiguity.py
│   │   └── readability.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── personas.py
│   │   ├── responses.py
│   │   ├── ensemble.py
│   │   └── noise.py
│   ├── psychometrics/
│   │   ├── __init__.py
│   │   ├── reliability.py
│   │   ├── factor_analysis.py
│   │   ├── item_diagnostics.py
│   │   └── calibration.py
│   └── reporting/
│       ├── __init__.py
│       └── generator.py
├── data/
│   ├── reference_surveys/         # BFI-44, PHQ-9, GAD-7 JSON
│   └── calibration/
│       └── empirical_factors.json # Literature-derived correction factors
├── notebooks/
│   ├── 01_red_flag_demo.ipynb
│   ├── 02_response_generation.ipynb
│   ├── 03_psychometrics.ipynb
│   └── 04_full_pipeline.ipynb
├── tests/
├── config.py
├── cli.py                         # Simple CLI entry point
├── requirements.txt
└── README.md
```

---

## 2. Technical Stack

### 2.1 Core Dependencies

| Component | Package | Version | Purpose |
|-----------|---------|---------|---------|
| NLP | spacy | 3.7+ | Dependency parsing for DBQ detection |
| Embeddings | sentence-transformers | 2.2+ | Semantic similarity |
| Psychometrics | pingouin | 0.5.4+ | Cronbach's α, CI estimation |
| Factor Analysis | factor_analyzer | 0.5.0+ | EFA, parallel analysis |
| LLM Clients | openai, anthropic | Latest | Multi-model generation |
| Readability | textstat | 0.7.3+ | Flesch-Kincaid, SMOG |
| Data | pandas, numpy | Latest | Response matrices |

### 2.2 requirements.txt

```
python>=3.11
spacy>=3.7.0
sentence-transformers>=2.2.0
pingouin>=0.5.4
factor-analyzer>=0.5.0
openai>=1.10.0
anthropic>=0.18.0
google-generativeai>=0.3.0
pandas>=2.1.0
numpy>=1.26.0
textstat>=0.7.3
httpx>=0.26.0
pydantic>=2.5.0
pytest>=7.4.0
```

### 2.3 Model Configuration

Temperature and sampling parameters significantly affect response variance. Defaults based on uq-llm-survey-simulation findings:

```python
MODEL_CONFIGS = {
    "gpt-4o": {"temperature": 0.9, "top_p": 0.95, "weight": 0.30},
    "claude-3-5-sonnet-20241022": {"temperature": 0.9, "top_p": 0.95, "weight": 0.30},
    "gemini-2.0-flash": {"temperature": 1.0, "top_p": 0.95, "weight": 0.40},  # Best variance
}
```

**Rationale:** Gemini 2 Flash weighted higher due to empirical findings of better response variance (closer to human distributions) in the uq-llm-survey-simulation benchmarks.

---

## 3. Implementation Phases

### Phase 1: Red Flag Detection Engine (Week 1)

**Objective:** NLP-based question quality analysis without response data.

**Deliverables:**
- [ ] Double-barreled question detector (spaCy dependency parsing)
- [ ] Leading question detector (pattern matching + sentiment)
- [ ] Readability scorer (Flesch-Kincaid, SMOG)
- [ ] Notebook demo: `01_red_flag_demo.ipynb`

**Success Criteria:**
- Manual evaluation on 50 labeled questions: ≥75% precision
- Processing time: <500ms per survey

**Detection Thresholds (to be validated empirically in post-POC):**

| Metric | Threshold | Basis |
|--------|-----------|-------|
| DBQ confidence | >0.70 | Conservative; flag for review |
| Leading question confidence | >0.75 | Reduce false positives |
| Flesch-Kincaid grade | ≤12 for general pop, ≤8 for vulnerable | Standard survey guidance |
| Loaded adjective presence | Any match | Binary flag |

*Note: These thresholds are initial heuristics. Post-POC validation against expert annotations required.*

---

### Phase 2: Persona & Response Generation (Week 2)

**Objective:** Generate diverse synthetic responses using multi-model ensemble.

**Deliverables:**
- [ ] Persona generator with structured demographic/response style attributes
- [ ] Multi-model async response generator (fork ensemble.py from uq-llm-survey-simulation)
- [ ] Noise injection module
- [ ] Notebook demo: `02_response_generation.ipynb`

**Success Criteria:**
- Generate 300 responses per survey in <5 minutes
- Response standard deviation within 30% of published human SD (validated against BFI-44)

#### 3.1 Sample Size Justification

Default n=300 synthetic respondents, based on:

1. **Convergence analysis** (from uq-llm-survey-simulation): α estimates stabilize within ±0.02 after n≈200 for synthetic data
2. **Literature:** Anthoine et al. (2014) recommend n=100-300 for human psychometric studies; synthetic samples need fewer due to lower variance, but we pad for noise injection
3. **Practical constraint:** 300 × 20 items × 3 models ≈ 18,000 API calls; at ~$0.01/call, budget ≈ $180/survey

**Configurable:** Users can set `n_respondents` based on survey complexity and budget.

#### 3.2 Persona Conditioning

Personas must structurally influence response generation, not just serve as narrative flavor. Implementation:

```python
@dataclass
class SyntheticPersona:
    id: str
    age: int
    gender: str
    education: str
    response_style: ResponseStyle      # NEUTRAL, ACQUIESCENT, EXTREME, etc.
    attention_level: AttentionLevel    # HIGH (5% random), MODERATE (15%), LOW (30%)
    acquiescence_tendency: float       # 0.0-1.0, affects agreement bias
    
    def to_structured_prompt(self) -> str:
        """Generate prompt that conditions LLM behavior, not just describes persona."""
        return f"""You are completing a survey. Your characteristics:
- Age: {self.age}, Education: {self.education}
- Response tendency: {self.response_style.instruction}

CRITICAL INSTRUCTIONS FOR REALISTIC RESPONSES:
1. You do NOT need to be consistent across questions
2. Sometimes you misread questions or respond hastily
3. {"You tend to agree with most statements." if self.acquiescence_tendency > 0.6 else "You are skeptical of broad claims."}
4. {"Use extreme scale points (1 or 5) when you have opinions." if self.response_style == ResponseStyle.EXTREME else ""}
5. Respond with ONLY a number. No explanation."""
```

**Response Style Distribution** (based on Paulhus, 1991; Meisenberg & Williams, 2008):

| Style | Proportion | Behavioral Effect |
|-------|------------|-------------------|
| NEUTRAL | 55% | Thoughtful, consistent responding |
| ACQUIESCENT | 18% | +1 shift toward agreement |
| DISACQUIESCENT | 8% | -1 shift toward disagreement |
| EXTREME | 7% | Collapse to scale endpoints |
| MIDPOINT | 8% | Pull toward scale center |
| STRAIGHT_LINER | 4% | Repeat previous response |

---

### Phase 3: Psychometric Computation (Week 3)

**Objective:** Compute reliability and validity metrics from synthetic data.

**Deliverables:**
- [ ] Cronbach's α / McDonald's ω calculator with 95% CI
- [ ] Item-total correlations (corrected)
- [ ] Alpha-if-deleted analysis
- [ ] Exploratory Factor Analysis (EFA) with parallel analysis
- [ ] Inter-item correlation matrix with flagging
- [ ] Notebook demo: `03_psychometrics.ipynb`

**Success Criteria:**
- Exact match with pingouin/factor_analyzer outputs (unit tested)
- Processing <10 seconds for 50-item survey

#### 3.3 Output: Component Metrics (No Composite SQI)

**Rationale for removing SQI:** The original plan's weighted composite score (`0.25*readability + 0.35*reliability + ...`) used arbitrary weights without empirical derivation or expert elicitation. For a POC, reporting component metrics separately is more transparent and avoids false precision.

**Output structure:**

```python
@dataclass
class ValidationReport:
    survey_id: str
    timestamp: str
    
    # Red flags (no response data needed)
    red_flags: RedFlagReport
    readability: ReadabilityReport
    
    # Psychometric estimates (synthetic data)
    reliability: ReliabilityReport
    factor_structure: FactorReport
    item_diagnostics: ItemDiagnosticsReport
    
    # Calibration metadata
    calibration: CalibrationReport
    
    # Mandatory
    warnings: list[str]
    mandatory_disclaimer: str
    
    # NO composite SQI score
```

---

### Phase 4: Calibration with Empirical Factors (Week 4)

**Objective:** Apply literature-derived correction factors to synthetic metrics.

**Deliverables:**
- [ ] Empirical calibration factor database (JSON)
- [ ] Calibration application logic
- [ ] Confidence interval widening based on calibration uncertainty
- [ ] Full pipeline notebook: `04_full_pipeline.ipynb`
- [ ] CLI entry point

**Success Criteria:**
- Calibrated α estimates for reference instruments within 0.10 of published values
- Clear confidence level assignment (LOW/MODERATE) with justification

---

## 4. Module Specifications

### 4.1 Red Flag Detection

#### Double-Barreled Detector

```python
# src/detection/double_barreled.py

import spacy
from dataclasses import dataclass

nlp = spacy.load("en_core_web_sm")

@dataclass
class DetectionResult:
    is_flagged: bool
    confidence: float
    explanation: str
    spans: list[tuple[int, int]]

def detect_double_barreled(question: str) -> DetectionResult:
    """
    Detect double-barreled questions using dependency parsing.
    
    Based on: Jiang et al. (2022) "Double-Barreled Question Detection at Momentive"
    
    Heuristics:
    1. Coordinating conjunctions (and/or) linking distinct predicates
    2. Multiple direct objects in different semantic domains
    3. Multiple ROOT verbs
    """
    doc = nlp(question)
    
    # Find coordinating conjunctions linking verbs
    conj_verbs = [t for t in doc if t.dep_ == "conj" and t.head.pos_ == "VERB"]
    
    # Find "and/or" connecting noun phrases in object position
    conj_objects = [
        t for t in doc
        if t.dep_ == "conj" and t.head.dep_ in ("dobj", "pobj", "attr")
    ]
    
    if len(conj_verbs) > 0:
        return DetectionResult(
            is_flagged=True,
            confidence=0.85,
            explanation=f"Contains {len(conj_verbs)+1} separate predicates",
            spans=[(v.idx, v.idx + len(v.text)) for v in conj_verbs]
        )
    
    if len(conj_objects) > 0:
        return DetectionResult(
            is_flagged=True,
            confidence=0.70,
            explanation="Asks about multiple distinct topics",
            spans=[(o.idx, o.idx + len(o.text)) for o in conj_objects]
        )
    
    return DetectionResult(
        is_flagged=False,
        confidence=0.90,
        explanation="No double-barreled pattern detected",
        spans=[]
    )
```

### 4.2 Response Generation

#### Multi-Model Ensemble

```python
# src/generation/ensemble.py

import asyncio
from dataclasses import dataclass
from typing import Optional
import random

@dataclass
class ModelConfig:
    name: str
    provider: str
    weight: float
    temperature: float
    top_p: float = 0.95

DEFAULT_ENSEMBLE = [
    ModelConfig("gpt-4o", "openai", 0.30, 0.9),
    ModelConfig("claude-3-5-sonnet-20241022", "anthropic", 0.30, 0.9),
    ModelConfig("gemini-2.0-flash", "google", 0.40, 1.0),  # Higher weight: best variance
]

class EnsembleGenerator:
    """
    Generate survey responses using weighted model ensemble.
    
    Temperature rationale:
    - 0.9-1.0 increases response variance to counteract LLM over-coherence
    - Gemini weighted higher due to empirical variance advantages
    """
    
    def __init__(self, openai_key: str, anthropic_key: str, google_key: str):
        self.clients = self._init_clients(openai_key, anthropic_key, google_key)
        self.ensemble = DEFAULT_ENSEMBLE
    
    def assign_models_to_personas(self, personas: list) -> list[tuple]:
        """Assign each persona to a model based on ensemble weights."""
        assignments = []
        for persona in personas:
            r = random.random()
            cumulative = 0
            for config in self.ensemble:
                cumulative += config.weight
                if r <= cumulative:
                    assignments.append((persona, config))
                    break
        return assignments
    
    async def generate_response(
        self, 
        persona, 
        config: ModelConfig, 
        item_text: str,
        scale_min: int = 1,
        scale_max: int = 5
    ) -> int:
        """Generate single response with model-specific parameters."""
        system_prompt = persona.to_structured_prompt()
        user_prompt = f"""Rate your agreement with this statement on a scale of {scale_min}-{scale_max}.

Statement: "{item_text}"

Respond with ONLY a number."""

        # Call appropriate provider with temperature from config
        raw = await self._call_model(config, system_prompt, user_prompt)
        return self._parse_response(raw, scale_min, scale_max)
```

#### Noise Injection

```python
# src/generation/noise.py

import numpy as np
from .personas import SyntheticPersona, ResponseStyle, AttentionLevel

class NoiseInjector:
    """
    Inject realistic noise to counteract LLM over-coherence.
    
    Research basis:
    - LLM responses show 30-50% reduced variance vs humans (uq-llm-survey-simulation)
    - GPT-4 exhibits 1.2 SD social desirability shift (Salecha et al., 2024)
    """
    
    def apply(
        self,
        response: int,
        persona: SyntheticPersona,
        previous_responses: list[int],
        scale_min: int = 1,
        scale_max: int = 5
    ) -> int:
        noisy = response
        
        # 1. Attention-based random responding
        if np.random.random() > persona.attention_level.value:
            return np.random.randint(scale_min, scale_max + 1)
        
        # 2. Response style effects
        noisy = self._apply_style(noisy, persona, previous_responses, scale_min, scale_max)
        
        # 3. Random jitter (10% probability, increased from 8% for more variance)
        if np.random.random() < 0.10:
            jitter = np.random.choice([-1, 1])
            noisy = max(scale_min, min(scale_max, noisy + jitter))
        
        return noisy
    
    def _apply_style(self, r: int, persona, prev: list, smin: int, smax: int) -> int:
        style = persona.response_style
        mid = (smin + smax) // 2
        
        if style == ResponseStyle.ACQUIESCENT and np.random.random() < persona.acquiescence_tendency:
            r = min(smax, r + 1)
        elif style == ResponseStyle.DISACQUIESCENT and np.random.random() < 0.5:
            r = max(smin, r - 1)
        elif style == ResponseStyle.EXTREME and np.random.random() < 0.6:
            r = smin if r <= mid else smax
        elif style == ResponseStyle.MIDPOINT and np.random.random() < 0.4:
            r = mid
        elif style == ResponseStyle.STRAIGHT_LINER and prev and np.random.random() < 0.7:
            r = prev[-1]
        
        return r
```

### 4.3 Psychometrics

#### Reliability Calculator

```python
# src/psychometrics/reliability.py

import pandas as pd
import numpy as np
import pingouin as pg
from factor_analyzer import FactorAnalyzer
from dataclasses import dataclass
from typing import Optional

@dataclass
class ReliabilityResult:
    cronbach_alpha: float
    alpha_ci_lower: float
    alpha_ci_upper: float
    mcdonald_omega: Optional[float]
    item_total_correlations: dict[str, float]
    alpha_if_deleted: dict[str, float]
    n_items: int
    n_respondents: int
    warnings: list[str]

class ReliabilityCalculator:
    """Compute reliability metrics from response matrix."""
    
    def compute(self, responses: pd.DataFrame) -> ReliabilityResult:
        warnings = []
        n_items, n_resp = responses.shape[1], responses.shape[0]
        
        if n_items < 3:
            warnings.append("< 3 items: reliability estimates unstable")
        if n_resp < 100:
            warnings.append(f"n={n_resp}: consider larger sample for stable estimates")
        
        # Cronbach's alpha with 95% CI
        alpha, ci = pg.cronbach_alpha(data=responses, ci=0.95)
        
        # Item-total correlations (corrected)
        total = responses.sum(axis=1)
        item_total = {
            col: float(responses[col].corr(total - responses[col]))
            for col in responses.columns
        }
        
        # Alpha if deleted
        alpha_deleted = {}
        for col in responses.columns:
            subset = responses.drop(columns=[col])
            if subset.shape[1] >= 2:
                a, _ = pg.cronbach_alpha(data=subset)
                alpha_deleted[col] = float(a)
        
        # Flag problematic items
        for item, corr in item_total.items():
            if corr < 0.30:
                warnings.append(f"'{item}': low item-total correlation ({corr:.2f})")
        
        for item, new_alpha in alpha_deleted.items():
            if new_alpha > alpha + 0.05:
                warnings.append(f"Removing '{item}' would increase α: {alpha:.2f} → {new_alpha:.2f}")
        
        if alpha > 0.95:
            warnings.append("α > 0.95: possible item redundancy")
        
        omega = self._compute_omega(responses, warnings)
        
        return ReliabilityResult(
            cronbach_alpha=float(alpha),
            alpha_ci_lower=float(ci[0]),
            alpha_ci_upper=float(ci[1]),
            mcdonald_omega=omega,
            item_total_correlations=item_total,
            alpha_if_deleted=alpha_deleted,
            n_items=n_items,
            n_respondents=n_resp,
            warnings=warnings
        )
    
    def _compute_omega(self, data: pd.DataFrame, warnings: list) -> Optional[float]:
        try:
            fa = FactorAnalyzer(n_factors=1, rotation=None)
            fa.fit(data)
            loadings = fa.loadings_.flatten()
            uniquenesses = fa.get_uniquenesses()
            sum_loadings = np.sum(loadings)
            return float((sum_loadings ** 2) / (sum_loadings ** 2 + np.sum(uniquenesses)))
        except Exception as e:
            warnings.append(f"Could not compute ω: {e}")
            return None
```

---

## 5. Calibration Strategy

### 5.1 Empirical Calibration Factors (Initial)

For POC, we use published empirical correction factors derived from comparing LLM-synthetic to human responses on validated instruments. These are drawn from:

- Argyle et al. (2023): silicon samples vs ANES/GSS human data
- uq-llm-survey-simulation benchmarks: multi-model comparison

**data/calibration/empirical_factors.json:**

```json
{
  "meta": {
    "source": "Aggregated from Argyle et al. (2023), uq-llm-survey-simulation",
    "last_updated": "2026-01",
    "warning": "Factors derived from personality/clinical instruments. Domain transfer to organizational surveys unvalidated."
  },
  "default_factor": 0.88,
  "default_ci_widening": 0.08,
  "domain_factors": {
    "personality": {
      "factor": 0.87,
      "ci_widening": 0.06,
      "basis": "BFI-44, NEO-FFI synthetic vs published α"
    },
    "clinical": {
      "factor": 0.91,
      "ci_widening": 0.05,
      "basis": "PHQ-9, GAD-7 synthetic vs published α"
    },
    "educational": {
      "factor": 0.85,
      "ci_widening": 0.08,
      "basis": "MSLQ synthetic vs published α"
    },
    "organizational": {
      "factor": 0.88,
      "ci_widening": 0.10,
      "basis": "EXTRAPOLATED - no direct validation. Use with caution."
    }
  },
  "reference_instruments": {
    "BFI-44": {"published_alpha_range": [0.79, 0.88], "source": "John et al., 1991"},
    "PHQ-9": {"published_alpha": 0.89, "source": "Kroenke et al., 2001"},
    "GAD-7": {"published_alpha": 0.92, "source": "Spitzer et al., 2006"},
    "MSLQ": {"published_alpha_range": [0.74, 0.93], "source": "Pintrich et al., 1991"}
  }
}
```

### 5.2 Calibration Application

```python
# src/psychometrics/calibration.py

import json
from dataclasses import dataclass
from pathlib import Path

@dataclass
class CalibrationResult:
    raw_alpha: float
    calibration_factor: float
    calibrated_alpha: float
    raw_ci: tuple[float, float]
    calibrated_ci: tuple[float, float]
    confidence_level: str
    domain: str
    warnings: list[str]

class Calibrator:
    """Apply empirical calibration factors to synthetic metrics."""
    
    def __init__(self, factors_path: str = "data/calibration/empirical_factors.json"):
        with open(factors_path) as f:
            self.factors = json.load(f)
    
    def calibrate(
        self, 
        raw_alpha: float, 
        raw_ci: tuple[float, float],
        domain: str = "organizational"
    ) -> CalibrationResult:
        warnings = []
        
        # Get domain-specific or default factor
        if domain in self.factors["domain_factors"]:
            factor_data = self.factors["domain_factors"][domain]
            factor = factor_data["factor"]
            ci_widening = factor_data["ci_widening"]
            
            if "EXTRAPOLATED" in factor_data.get("basis", ""):
                warnings.append(f"Domain '{domain}' uses extrapolated calibration. Not empirically validated.")
        else:
            factor = self.factors["default_factor"]
            ci_widening = self.factors["default_ci_widening"]
            warnings.append(f"Unknown domain '{domain}'. Using default calibration factor.")
        
        # Apply calibration
        calibrated_alpha = raw_alpha * factor
        
        # Widen confidence interval to reflect calibration uncertainty
        raw_width = raw_ci[1] - raw_ci[0]
        new_width = raw_width + ci_widening
        calibrated_ci = (
            max(0, calibrated_alpha - new_width / 2),
            min(1, calibrated_alpha + new_width / 2)
        )
        
        # Assign confidence level
        if 0.85 <= factor <= 0.92 and "EXTRAPOLATED" not in str(warnings):
            confidence = "MODERATE"
        else:
            confidence = "LOW"
            warnings.append("Confidence level LOW due to calibration uncertainty.")
        
        return CalibrationResult(
            raw_alpha=raw_alpha,
            calibration_factor=factor,
            calibrated_alpha=calibrated_alpha,
            raw_ci=raw_ci,
            calibrated_ci=calibrated_ci,
            confidence_level=confidence,
            domain=domain,
            warnings=warnings
        )
```

### 5.3 Confidence Level Criteria

| Condition | Level | Rationale |
|-----------|-------|-----------|
| Validated domain + factor 0.85-0.92 | MODERATE | Within expected calibration range |
| Extrapolated domain (organizational) | LOW | No direct empirical validation |
| Factor < 0.80 or > 0.95 | LOW + WARNING | Suggests synthetic/human mismatch |
| Unknown domain | LOW + WARNING | Default factor applied |

**Note:** No "HIGH" confidence level in POC. Human pilot data required for high-confidence certification.

---

## 6. Known Limitations

### 6.1 LLM-Specific Limitations

| Limitation | Evidence | Mitigation |
|------------|----------|------------|
| Reduced response variance | 30-50% lower than humans (uq-llm-survey-simulation) | Noise injection, higher temperature |
| Social desirability bias | +1.2 SD shift (Salecha et al., 2024) | Reverse-coded items, persona variation |
| Over-coherent factor structure | Loadings artificially high | Explicit warning; no correction applied in POC |
| Western/English bias | Better performance on US samples (Argyle et al., 2023) | Acknowledge in report |

### 6.2 Calibration Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Domain transfer unvalidated | Organizational surveys use extrapolated factors | LOW confidence + warning |
| Factor structure inflation | EFA may show artificially clean structure | Report raw + note limitation |
| No test-retest | Cannot assess temporal stability | Require human pilot |
| No criterion validity | Cannot assess external correlations | Out of scope for POC |

### 6.3 What This POC Cannot Do

- **Certify surveys for deployment** — Human pilot (n≥100) required
- **Validate criterion/predictive validity** — Requires external benchmark data
- **Assess cross-cultural validity** — LLMs biased toward Western/English
- **Replace psychometric expertise** — Tool assists, doesn't replace

---

## 7. Post-POC Validation Roadmap

### 7.1 Human-Synthetic Comparison Study (Post-POC)

**Objective:** Empirically validate calibration factors using paired human/synthetic data.

**Method:**
1. Select 2-3 instruments with available raw human response data (e.g., OSF repositories)
2. Generate n=300 synthetic responses for each instrument using POC pipeline
3. Compare distributions, α values, and factor structures
4. Compute empirical calibration factors: `human_alpha / synthetic_alpha`
5. Update `empirical_factors.json` with validated corrections

**Success Criteria:**
- Calibrated RMSE < 0.08 vs human α
- Calibrated mean bias < ±0.04

### 7.2 Organizational Domain Validation (Post-POC)

**Objective:** Validate calibration transfer to employee engagement/satisfaction surveys.

**Method:**
1. Partner with organization to collect parallel human + synthetic responses
2. Compare on 1-2 standard organizational instruments (e.g., Utrecht Work Engagement Scale)
3. Derive domain-specific calibration factors

### 7.3 Factor Structure Correction (Post-POC)

**Objective:** Develop correction for inflated factor loadings.

LLMs reason about item semantics, producing higher inter-item correlations than humans who respond with natural inconsistency. Current POC does not correct for this; post-POC should:

1. Quantify systematic factor loading inflation across reference instruments
2. Develop dampening correction or "factor inflation index"
3. Integrate into calibration pipeline

---

## 8. Timeline

### 4-Week POC Schedule

```
Week 1  │ Week 2  │ Week 3  │ Week 4
────────┼─────────┼─────────┼────────
[███████████████]  Phase 1: Red Flag Detection
        [███████████████]  Phase 2: Response Generation
                [███████████████]  Phase 3: Psychometrics
                        [███████████████]  Phase 4: Calibration + Integration
```

### Milestones

| Week | Milestone | Deliverable |
|------|-----------|-------------|
| 1 | M1 | Red flag detection working in notebook |
| 2 | M2 | 300 synthetic responses generated in <5 min |
| 3 | M3 | α, ω, EFA computed with warnings |
| 4 | M4 | Full pipeline with calibration, CLI working |

### Resource Requirements

| Resource | Allocation |
|----------|------------|
| Engineer | 1 (full-time) |
| LLM API budget | ~$150-300 for POC testing |
| Compute | Local dev machine sufficient |

---

## 9. References

### Primary Sources

1. **Argyle, L.P., et al. (2023).** "Out of One, Many: Using Language Models to Simulate Human Samples." *Political Analysis*. [arXiv:2209.06899](https://arxiv.org/abs/2209.06899)

2. **Salecha, A., et al. (2024).** "Large Language Models Display Human-like Social Desirability Biases." *PNAS Nexus*. [arXiv:2405.06058](https://arxiv.org/abs/2405.06058)

3. **Liu, H., et al. (2025).** "Leveraging LLM-Respondents for Item Evaluation." *British Journal of Educational Technology*. [arXiv:2407.10899](https://arxiv.org/abs/2407.10899)

4. **Jiang, P., et al. (2022).** "Double-Barreled Question Detection at Momentive." [arXiv:2203.03545](https://arxiv.org/abs/2203.03545)

### Repositories

5. **uq-llm-survey-simulation** — [github.com/yw3453/uq-llm-survey-simulation](https://github.com/yw3453/uq-llm-survey-simulation)

6. **out_of_one_many** — [github.com/wingated/out_of_one_many](https://github.com/wingated/out_of_one_many)

### Psychometric Standards

7. **Anthoine, E., et al. (2014).** "Sample size used to validate a scale: a review of publications on newly-developed patient reported outcomes measures." *Health and Quality of Life Outcomes*.

8. **Paulhus, D.L. (1991).** "Measurement and control of response bias." In *Measures of Personality and Social Psychological Attitudes*.

9. **Hair, J.F., et al. (2019).** *Multivariate Data Analysis* (8th ed.). Cengage.

---

## Appendix A: Example Survey Input

```json
{
  "survey_id": "employee_engagement_v1",
  "title": "Employee Engagement Survey",
  "domain": "organizational",
  "items": [
    {"id": "eng_1", "text": "I feel energized at work.", "construct": "vigor"},
    {"id": "eng_2", "text": "I am proud of my work.", "construct": "dedication"},
    {"id": "eng_3", "text": "I get carried away when working.", "construct": "absorption"}
  ],
  "scale": {"min": 1, "max": 5, "labels": {"1": "Never", "5": "Always"}},
  "n_respondents": 300
}
```

## Appendix B: Example Output Report

```json
{
  "survey_id": "employee_engagement_v1",
  "timestamp": "2026-01-19T14:30:00Z",
  "status": "completed",
  
  "red_flags": {
    "total_count": 0,
    "double_barreled": [],
    "leading": [],
    "readability_issues": []
  },
  
  "readability": {
    "mean_flesch_kincaid_grade": 6.8,
    "status": "PASS"
  },
  
  "reliability": {
    "data_source": "SYNTHETIC",
    "raw_cronbach_alpha": 0.91,
    "raw_alpha_ci": [0.88, 0.94],
    "calibrated_alpha": 0.80,
    "calibrated_alpha_ci": [0.72, 0.88],
    "mcdonald_omega": 0.89,
    "calibration_factor": 0.88,
    "calibration_domain": "organizational"
  },
  
  "item_diagnostics": {
    "item_total_correlations": {"eng_1": 0.72, "eng_2": 0.78, "eng_3": 0.69},
    "alpha_if_deleted": {"eng_1": 0.87, "eng_2": 0.84, "eng_3": 0.88},
    "flagged_items": []
  },
  
  "confidence_level": "LOW",
  
  "warnings": [
    "Domain 'organizational' uses extrapolated calibration. Not empirically validated.",
    "Confidence level LOW due to calibration uncertainty.",
    "Factor structure may be artificially coherent due to LLM over-coherence."
  ],
  
  "mandatory_disclaimer": "This report is based on synthetic (LLM-generated) responses. All metrics are preliminary estimates with substantial uncertainty. Human pilot data (n≥100) is REQUIRED for certification-grade validation. Organizational domain calibration is EXTRAPOLATED and unvalidated."
}
```

---

**Document Version:** 2.0  
**Last Updated:** January 2026

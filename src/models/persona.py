"""Synthetic persona models for survey response generation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import uuid


class ResponseStyle(Enum):
    """
    Response style tendencies that affect survey responses.
    
    Proportions are engineering estimates based on survey methodology literature.
    No single source provides population prevalence rates.
    """
    
    NEUTRAL = "neutral"           # 55% - Thoughtful, consistent responding
    ACQUIESCENT = "acquiescent"   # 18% - Tendency to agree
    DISACQUIESCENT = "disacquiescent"  # 8% - Tendency to disagree
    EXTREME = "extreme"           # 7% - Use scale endpoints
    MIDPOINT = "midpoint"         # 8% - Gravitate toward center
    STRAIGHT_LINER = "straight_liner"  # 4% - Repeat previous response
    
    @property
    def instruction(self) -> str:
        """Return behavioral instruction for LLM prompting."""
        instructions = {
            ResponseStyle.NEUTRAL: "You respond thoughtfully and consider each question carefully.",
            ResponseStyle.ACQUIESCENT: "You tend to agree with most statements presented to you.",
            ResponseStyle.DISACQUIESCENT: "You are skeptical and tend to disagree with broad claims.",
            ResponseStyle.EXTREME: "You have strong opinions and prefer definitive responses.",
            ResponseStyle.MIDPOINT: "You often see both sides and tend toward moderate responses.",
            ResponseStyle.STRAIGHT_LINER: "You respond quickly without much deliberation.",
        }
        return instructions.get(self, "You respond naturally.")


class AttentionLevel(Enum):
    """
    Attention level affecting response quality.
    
    Values represent probability of giving an attentive (non-random) response.
    """
    
    HIGH = 0.95      # 5% random responding
    MODERATE = 0.85  # 15% random responding
    LOW = 0.70       # 30% random responding
    
    @classmethod
    def from_proportion(cls, high: float = 0.60, moderate: float = 0.30) -> "AttentionLevel":
        """Sample an attention level based on population proportions."""
        import random
        r = random.random()
        if r < high:
            return cls.HIGH
        elif r < high + moderate:
            return cls.MODERATE
        else:
            return cls.LOW


@dataclass
class PersonaConfig:
    """Configuration for persona generation."""
    
    # Demographics distribution
    age_range: tuple[int, int] = (18, 75)
    genders: list[str] = field(default_factory=lambda: ["male", "female", "non-binary"])
    gender_weights: list[float] = field(default_factory=lambda: [0.48, 0.48, 0.04])
    education_levels: list[str] = field(default_factory=lambda: [
        "high_school", "some_college", "bachelors", "masters", "doctorate"
    ])
    education_weights: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.30, 0.15, 0.05])
    
    # Response style distribution (engineering estimates)
    style_weights: dict[ResponseStyle, float] = field(default_factory=lambda: {
        ResponseStyle.NEUTRAL: 0.55,
        ResponseStyle.ACQUIESCENT: 0.18,
        ResponseStyle.DISACQUIESCENT: 0.08,
        ResponseStyle.EXTREME: 0.07,
        ResponseStyle.MIDPOINT: 0.08,
        ResponseStyle.STRAIGHT_LINER: 0.04,
    })
    
    # Attention level distribution
    attention_high_proportion: float = 0.60
    attention_moderate_proportion: float = 0.30


@dataclass
class SyntheticPersona:
    """
    Synthetic respondent persona for survey simulation.
    
    Personas condition LLM behavior to produce varied, realistic responses.
    """
    
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    age: int = 35
    gender: str = "unspecified"
    education: str = "bachelors"
    response_style: ResponseStyle = ResponseStyle.NEUTRAL
    attention_level: AttentionLevel = AttentionLevel.HIGH
    acquiescence_tendency: float = 0.3  # 0.0-1.0, affects agreement bias
    
    def to_structured_prompt(self) -> str:
        """
        Generate prompt that conditions LLM behavior.
        
        The prompt includes behavioral instructions, not just descriptive attributes,
        to actually influence response patterns.
        """
        # Build demographic context
        demo_lines = [
            f"- Age: {self.age}",
            f"- Education level: {self.education.replace('_', ' ')}",
        ]
        if self.gender != "unspecified":
            demo_lines.insert(1, f"- Gender: {self.gender}")
        
        # Build behavioral instructions
        behavior_instructions = [
            "CRITICAL INSTRUCTIONS FOR REALISTIC RESPONSES:",
            "1. You do NOT need to be perfectly consistent across questions",
            "2. Sometimes you may misread questions or respond hastily",
        ]
        
        # Add style-specific instructions
        if self.response_style == ResponseStyle.ACQUIESCENT or self.acquiescence_tendency > 0.6:
            behavior_instructions.append("3. You tend to agree with most statements presented to you")
        elif self.response_style == ResponseStyle.DISACQUIESCENT:
            behavior_instructions.append("3. You are skeptical of broad claims and generalizations")
        elif self.response_style == ResponseStyle.EXTREME:
            behavior_instructions.append("3. Use extreme scale points (1 or 5) when you have opinions")
        elif self.response_style == ResponseStyle.MIDPOINT:
            behavior_instructions.append("3. You often see merit in multiple perspectives")
        else:
            behavior_instructions.append("3. Respond based on your genuine first impression")
        
        behavior_instructions.append("4. Respond with ONLY a number. No explanation.")
        
        prompt = f"""You are completing a survey. Your characteristics:
{chr(10).join(demo_lines)}
- Response tendency: {self.response_style.instruction}

{chr(10).join(behavior_instructions)}"""
        
        return prompt
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "age": self.age,
            "gender": self.gender,
            "education": self.education,
            "response_style": self.response_style.value,
            "attention_level": self.attention_level.name,
            "acquiescence_tendency": self.acquiescence_tendency,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "SyntheticPersona":
        """Create from dictionary."""
        return cls(
            id=data.get("id", str(uuid.uuid4())[:8]),
            age=data.get("age", 35),
            gender=data.get("gender", "unspecified"),
            education=data.get("education", "bachelors"),
            response_style=ResponseStyle(data.get("response_style", "neutral")),
            attention_level=AttentionLevel[data.get("attention_level", "HIGH")],
            acquiescence_tendency=data.get("acquiescence_tendency", 0.3),
        )

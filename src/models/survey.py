"""Survey data models."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Scale:
    """Likert or similar response scale."""
    
    min_value: int = 1
    max_value: int = 5
    labels: dict[int, str] = field(default_factory=dict)
    
    @property
    def midpoint(self) -> float:
        """Return scale midpoint."""
        return (self.min_value + self.max_value) / 2
    
    @property
    def range(self) -> int:
        """Return scale range."""
        return self.max_value - self.min_value
    
    def validate_response(self, value: int) -> bool:
        """Check if response is within valid range."""
        return self.min_value <= value <= self.max_value


@dataclass
class Item:
    """Single survey item/question."""
    
    id: str
    text: str
    construct: Optional[str] = None
    is_reverse_coded: bool = False
    scale: Optional[Scale] = None  # If None, uses survey-level scale
    
    def reverse_score(self, value: int, scale: Scale) -> int:
        """Reverse-code a response value."""
        if not self.is_reverse_coded:
            return value
        return scale.max_value + scale.min_value - value


@dataclass
class Survey:
    """Complete survey instrument."""
    
    survey_id: str
    title: str
    items: list[Item]
    scale: Scale = field(default_factory=Scale)
    domain: str = "general"
    description: Optional[str] = None
    n_respondents: int = 300
    
    def __post_init__(self):
        # Assign survey-level scale to items without explicit scale
        for item in self.items:
            if item.scale is None:
                item.scale = self.scale
    
    @property
    def n_items(self) -> int:
        """Return number of items."""
        return len(self.items)
    
    @property
    def constructs(self) -> list[str]:
        """Return unique constructs in the survey."""
        return list(set(item.construct for item in self.items if item.construct))
    
    def get_items_by_construct(self, construct: str) -> list[Item]:
        """Return items belonging to a specific construct."""
        return [item for item in self.items if item.construct == construct]
    
    @classmethod
    def from_dict(cls, data: dict) -> "Survey":
        """Create Survey from dictionary (e.g., loaded from JSON)."""
        scale_data = data.get("scale", {})
        scale = Scale(
            min_value=scale_data.get("min", 1),
            max_value=scale_data.get("max", 5),
            labels={int(k): v for k, v in scale_data.get("labels", {}).items()},
        )
        
        items = [
            Item(
                id=item["id"],
                text=item["text"],
                construct=item.get("construct"),
                is_reverse_coded=item.get("is_reverse_coded", False),
            )
            for item in data.get("items", [])
        ]
        
        return cls(
            survey_id=data["survey_id"],
            title=data.get("title", "Untitled Survey"),
            items=items,
            scale=scale,
            domain=data.get("domain", "general"),
            description=data.get("description"),
            n_respondents=data.get("n_respondents", 300),
        )
    
    def to_dict(self) -> dict:
        """Convert Survey to dictionary for JSON serialization."""
        return {
            "survey_id": self.survey_id,
            "title": self.title,
            "domain": self.domain,
            "description": self.description,
            "n_respondents": self.n_respondents,
            "scale": {
                "min": self.scale.min_value,
                "max": self.scale.max_value,
                "labels": self.scale.labels,
            },
            "items": [
                {
                    "id": item.id,
                    "text": item.text,
                    "construct": item.construct,
                    "is_reverse_coded": item.is_reverse_coded,
                }
                for item in self.items
            ],
        }

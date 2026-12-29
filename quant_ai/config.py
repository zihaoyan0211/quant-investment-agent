from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ResearchConfig:
    periods_per_year: int = 252
    annual_risk_free_rate: float = 0.0

    def __post_init__(self):
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive")
        if not math.isfinite(self.annual_risk_free_rate) or self.annual_risk_free_rate <= -1:
            raise ValueError("annual_risk_free_rate must be finite and greater than -1")

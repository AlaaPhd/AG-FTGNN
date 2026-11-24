from dataclasses import dataclass

import numpy as np


@dataclass
class FitResult:
    model: object
    validation_scores: np.ndarray
    validation_ap: float
    step: int
    seconds: float
    history: list[dict]
    k: int | None = None

from dataclasses import dataclass

import numpy as np


@dataclass
class BatchGraph:
    neighbors: np.ndarray
    means: np.ndarray

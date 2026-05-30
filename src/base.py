from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class ConstraintProblem(ABC):
    """
    Abstract Base Class for domains involving valid and impossible states.
    """

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Returns domain metadata (dims, class names, etc.)."""
        pass

    @abstractmethod
    def generate_valid_samples(self, n_samples: int) -> dict[str, np.ndarray]:
        """
        Generates samples from the valid joint distribution P(X, Y).

        Returns:
            Dict containing keys like 'X', 'y_main', 'y_sub'.
        """
        pass

    @abstractmethod
    def generate_impossible_probes(self, n_samples: int) -> dict[str, np.ndarray]:
        """
        Generates samples that violate domain constraints.
        Used to penalize the model during training (Constraint Loss).

        Returns:
            Dict containing 'X' (features) and 'y_forced' (invalid labels).
        """
        pass

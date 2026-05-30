from typing import Any

import numpy as np

from base import ConstraintProblem


class CircleUpperLowerEnv(ConstraintProblem):
    """
    Seed controls:
    - domain limit (canvas size)
    - translation (positioning of the ellipse center)
    - scaling (size of the ellipse)
    - rotation (orientation)
    - boundary split (random secant line relative to the center)
    """

    def __init__(self, seed: int = 5):
        self.rng = np.random.default_rng(seed)

        self.limit = self.rng.uniform(2.0, 4.0)

        safe_zone = self.limit * 0.5
        self.center = self.rng.uniform(-safe_zone, safe_zone, size=2)

        base_scale = self.limit * self.rng.uniform(0.2, 0.5)
        self.r_x = self.rng.uniform(0.8, 1.2) * base_scale
        self.r_y = self.rng.uniform(0.8, 1.2) * base_scale

        self.ellipse_angle = self.rng.uniform(0, 2 * np.pi)
        c, s = np.cos(-self.ellipse_angle), np.sin(-self.ellipse_angle)
        self.rot_mat = np.array([[c, -s], [s, c]])

        self.q_curvature = self.rng.uniform(-1.5, 1.5) / base_scale

        self.q_angle = self.rng.uniform(0, 2 * np.pi)
        self.q_cos = np.cos(self.q_angle)
        self.q_sin = np.sin(self.q_angle)

        min_r = min(self.r_x, self.r_y)
        self.q_bias = self.rng.uniform(-0.5 * min_r, 0.5 * min_r)

    def get_metadata(self) -> dict[str, Any]:
        return {
            "domain": "RandomAffineEllipse_QuadraticSplit",
            "limit": self.limit,
            "center": self.center,
            "ellipse_params": {
                "r_x": self.r_x,
                "r_y": self.r_y,
                "angle": self.ellipse_angle,
            },
            "boundary_params": {
                "curvature": self.q_curvature,
                "angle": self.q_angle,
                "bias": self.q_bias,
            },
            "input_dim": 2,
            "classes_sub": {0: "N/A", 1: "Side_A", 2: "Side_B"},
        }

    def _generate_X(self, n: int) -> np.ndarray:
        return self.rng.uniform(-self.limit, self.limit, size=(n, 2))

    def _is_inside_ellipse(self, X: np.ndarray) -> np.ndarray:
        # get coords
        X_centered = X - self.center

        # rotate
        X_rot = X_centered @ self.rot_mat.T

        # scale
        X_norm = X_rot / np.array([self.r_x, self.r_y])

        return np.linalg.norm(X_norm, axis=1) <= 1.0

    def _get_decision_value(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self.center
        x_prime = X_centered[:, 0] * self.q_cos - X_centered[:, 1] * self.q_sin
        y_prime = X_centered[:, 0] * self.q_sin + X_centered[:, 1] * self.q_cos
        parabola_y = (self.q_curvature * (x_prime**2)) + self.q_bias
        return y_prime - parabola_y

    def generate_valid_samples(self, n_samples: int) -> dict[str, np.ndarray]:
        X = self._generate_X(n_samples)

        is_inside = self._is_inside_ellipse(X)
        y_main = is_inside.astype(int)
        y_sub = np.zeros(n_samples, dtype=int)

        line_val = self._get_decision_value(X)

        y_sub[is_inside & (line_val > 0)] = 1
        y_sub[is_inside & (line_val <= 0)] = 2

        return {"X": X, "y_main": y_main, "y_sub": y_sub}

    def generate_impossible_probes(self, n_samples: int) -> dict[str, np.ndarray]:
        # oversample to ensure we find enough points outside the specific shape
        X_candidates = self._generate_X(n_samples * 5)
        is_inside = self._is_inside_ellipse(X_candidates)

        X_out = X_candidates[~is_inside][:n_samples]

        if len(X_out) < n_samples:
            print(f"arning: only found {len(X_out)} impossible samples.")

        y_sub_forced = self.rng.choice([1, 2], size=len(X_out))

        return {"X": X_out, "y_sub_forced": y_sub_forced}

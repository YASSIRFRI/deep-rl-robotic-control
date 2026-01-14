"""
Tree-structured Parzen Estimator (TPE) Optimizer

This module implements the TPE algorithm for hyperparameter optimization.
TPE models P(x|y) using two separate kernel density estimators:
- l(x): KDE fitted on observations where y < y* (good observations)
- g(x): KDE fitted on observations where y >= y* (bad observations)

The acquisition function is EI(x) proportional to l(x)/g(x).
"""

import numpy as np
from scipy.stats import gaussian_kde
from typing import Dict, List, Tuple, Any, Optional, Callable
import json
import os
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


@dataclass
class HyperparameterSpace:
    """Defines a hyperparameter with its type and bounds."""
    name: str
    param_type: str  # 'float', 'int', 'loguniform', 'categorical'
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[List[Any]] = None

    def sample_uniform(self, rng: np.random.Generator) -> Any:
        """Sample uniformly from the parameter space."""
        if self.param_type == 'float':
            return rng.uniform(self.low, self.high)
        elif self.param_type == 'int':
            return rng.integers(int(self.low), int(self.high) + 1)
        elif self.param_type == 'loguniform':
            log_val = rng.uniform(np.log(self.low), np.log(self.high))
            return np.exp(log_val)
        elif self.param_type == 'categorical':
            return rng.choice(self.choices)
        else:
            raise ValueError(f"Unknown parameter type: {self.param_type}")

    def to_unit(self, value: Any) -> float:
        """Transform value to unit interval [0, 1] for KDE."""
        if self.param_type == 'float':
            return (value - self.low) / (self.high - self.low)
        elif self.param_type == 'int':
            return (value - self.low) / (self.high - self.low)
        elif self.param_type == 'loguniform':
            log_val = np.log(value)
            return (log_val - np.log(self.low)) / (np.log(self.high) - np.log(self.low))
        elif self.param_type == 'categorical':
            return self.choices.index(value) / max(1, len(self.choices) - 1)
        else:
            raise ValueError(f"Unknown parameter type: {self.param_type}")

    def from_unit(self, unit_value: float) -> Any:
        """Transform unit interval value back to original space."""
        unit_value = np.clip(unit_value, 0, 1)
        if self.param_type == 'float':
            return self.low + unit_value * (self.high - self.low)
        elif self.param_type == 'int':
            return int(round(self.low + unit_value * (self.high - self.low)))
        elif self.param_type == 'loguniform':
            log_val = np.log(self.low) + unit_value * (np.log(self.high) - np.log(self.low))
            return np.exp(log_val)
        elif self.param_type == 'categorical':
            idx = int(round(unit_value * (len(self.choices) - 1)))
            return self.choices[idx]
        else:
            raise ValueError(f"Unknown parameter type: {self.param_type}")


class TPEOptimizer:
    """
    Tree-structured Parzen Estimator for hyperparameter optimization.

    The TPE algorithm maintains two density estimators:
    - l(x): density of hyperparameters that led to good results
    - g(x): density of hyperparameters that led to poor results

    New candidates are sampled by maximizing l(x)/g(x), which is equivalent
    to maximizing the expected improvement under certain assumptions.
    """

    def __init__(
        self,
        param_space: List[HyperparameterSpace],
        gamma: float = 0.25,
        n_startup_trials: int = 10,
        n_ei_candidates: int = 24,
        seed: int = 42,
        minimize: bool = False
    ):
        """
        Initialize the TPE optimizer.

        Args:
            param_space: List of HyperparameterSpace objects defining the search space
            gamma: Quantile threshold for splitting good/bad observations (default 0.25)
            n_startup_trials: Number of random trials before using TPE (default 10)
            n_ei_candidates: Number of candidates to sample for EI optimization (default 24)
            seed: Random seed for reproducibility
            minimize: If True, minimize the objective; if False, maximize (default False for reward)
        """
        self.param_space = param_space
        self.param_names = [p.name for p in param_space]
        self.gamma = gamma
        self.n_startup_trials = n_startup_trials
        self.n_ei_candidates = n_ei_candidates
        self.minimize = minimize
        self.rng = np.random.default_rng(seed)

        # Storage for observations
        self.observations: List[Dict[str, Any]] = []
        self.scores: List[float] = []

        # KDE bandwidth scaling factor
        self.kde_bandwidth_factor = 1.0

    def _observations_to_array(self, observations: List[Dict[str, Any]]) -> np.ndarray:
        """Convert list of observation dicts to numpy array in unit space."""
        n_obs = len(observations)
        n_params = len(self.param_space)
        arr = np.zeros((n_obs, n_params))

        for i, obs in enumerate(observations):
            for j, param in enumerate(self.param_space):
                arr[i, j] = param.to_unit(obs[param.name])

        return arr

    def _fit_kde(self, observations: List[Dict[str, Any]]) -> Optional[gaussian_kde]:
        """Fit a Gaussian KDE to observations in unit space."""
        if len(observations) < 2:
            return None

        arr = self._observations_to_array(observations)

        # Add small noise to avoid singular matrix
        arr = arr + self.rng.normal(0, 1e-6, arr.shape)

        try:
            # Use Scott's rule with adjustment
            kde = gaussian_kde(arr.T, bw_method='scott')
            kde.set_bandwidth(kde.factor * self.kde_bandwidth_factor)
            return kde
        except np.linalg.LinAlgError:
            # If KDE fails, return None
            return None

    def _split_observations(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split observations into good (l) and bad (g) groups based on gamma quantile."""
        if len(self.observations) == 0:
            return [], []

        scores = np.array(self.scores)
        if self.minimize:
            # For minimization, lower is better
            threshold = np.quantile(scores, self.gamma)
            good_mask = scores <= threshold
        else:
            # For maximization (reward), higher is better
            threshold = np.quantile(scores, 1 - self.gamma)
            good_mask = scores >= threshold

        good_obs = [obs for obs, is_good in zip(self.observations, good_mask) if is_good]
        bad_obs = [obs for obs, is_good in zip(self.observations, good_mask) if not is_good]

        return good_obs, bad_obs

    def _sample_from_kde(self, kde: gaussian_kde, n_samples: int) -> np.ndarray:
        """Sample from KDE and clip to unit interval."""
        samples = kde.resample(n_samples, seed=self.rng).T
        return np.clip(samples, 0, 1)

    def _compute_ei_scores(
        self,
        candidates: np.ndarray,
        l_kde: gaussian_kde,
        g_kde: gaussian_kde
    ) -> np.ndarray:
        """Compute EI scores (l(x)/g(x)) for candidates."""
        l_scores = l_kde.evaluate(candidates.T)
        g_scores = g_kde.evaluate(candidates.T)

        # Avoid division by zero
        g_scores = np.maximum(g_scores, 1e-10)

        return l_scores / g_scores

    def suggest(self) -> Dict[str, Any]:
        """
        Suggest next hyperparameters to try.

        Returns:
            Dictionary mapping parameter names to suggested values
        """
        # During startup, sample uniformly
        if len(self.observations) < self.n_startup_trials:
            return self._sample_uniform()

        # Split observations into good and bad
        good_obs, bad_obs = self._split_observations()

        # Need at least 2 observations in each group for KDE
        if len(good_obs) < 2 or len(bad_obs) < 2:
            return self._sample_uniform()

        # Fit KDEs
        l_kde = self._fit_kde(good_obs)
        g_kde = self._fit_kde(bad_obs)

        if l_kde is None or g_kde is None:
            return self._sample_uniform()

        # Sample candidates from l(x)
        candidates = self._sample_from_kde(l_kde, self.n_ei_candidates)

        # Compute EI scores and select best
        ei_scores = self._compute_ei_scores(candidates, l_kde, g_kde)
        best_idx = np.argmax(ei_scores)
        best_candidate = candidates[best_idx]

        # Convert back to original parameter space
        suggestion = {}
        for i, param in enumerate(self.param_space):
            suggestion[param.name] = param.from_unit(best_candidate[i])

        return suggestion

    def _sample_uniform(self) -> Dict[str, Any]:
        """Sample hyperparameters uniformly from the search space."""
        return {
            param.name: param.sample_uniform(self.rng)
            for param in self.param_space
        }

    def observe(self, params: Dict[str, Any], score: float):
        """
        Record an observation (hyperparameters and resulting score).

        Args:
            params: Dictionary of hyperparameter values
            score: The objective value (e.g., mean reward after training)
        """
        self.observations.append(params.copy())
        self.scores.append(score)

    def get_best(self) -> Tuple[Dict[str, Any], float]:
        """
        Get the best hyperparameters observed so far.

        Returns:
            Tuple of (best_params, best_score)
        """
        if len(self.observations) == 0:
            raise ValueError("No observations recorded yet")

        scores = np.array(self.scores)
        if self.minimize:
            best_idx = np.argmin(scores)
        else:
            best_idx = np.argmax(scores)

        return self.observations[best_idx], self.scores[best_idx]

    def save_results(self, filepath: str):
        """Save optimization results to JSON file."""
        results = {
            'observations': self.observations,
            'scores': self.scores,
            'best_params': self.get_best()[0] if self.observations else None,
            'best_score': self.get_best()[1] if self.observations else None,
            'n_trials': len(self.observations),
            'param_space': [
                {
                    'name': p.name,
                    'type': p.param_type,
                    'low': p.low,
                    'high': p.high,
                    'choices': p.choices
                }
                for p in self.param_space
            ]
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)

    def load_results(self, filepath: str):
        """Load previous optimization results from JSON file."""
        with open(filepath, 'r') as f:
            results = json.load(f)

        self.observations = results['observations']
        self.scores = results['scores']


def create_ppo_param_space() -> List[HyperparameterSpace]:
    """Create the hyperparameter search space for PPO."""
    return [
        HyperparameterSpace('learning_rate', 'loguniform', low=1e-6, high=1e-3),
        HyperparameterSpace('num_steps', 'int', low=256, high=4096),
        HyperparameterSpace('num_minibatches', 'categorical', choices=[4, 8, 16, 32, 64]),
        HyperparameterSpace('update_epochs', 'int', low=3, high=20),
        HyperparameterSpace('gamma', 'float', low=0.9, high=0.999),
        HyperparameterSpace('gae_lambda', 'float', low=0.8, high=0.99),
        HyperparameterSpace('clip_coef', 'float', low=0.05, high=0.3),
        HyperparameterSpace('ent_coef', 'loguniform', low=1e-6, high=0.1),
        HyperparameterSpace('vf_coef', 'float', low=0.1, high=1.0),
        HyperparameterSpace('max_grad_norm', 'float', low=0.1, high=2.0),
    ]


def create_sac_param_space() -> List[HyperparameterSpace]:
    """Create the hyperparameter search space for SAC."""
    return [
        HyperparameterSpace('policy_lr', 'loguniform', low=1e-5, high=1e-2),
        HyperparameterSpace('q_lr', 'loguniform', low=1e-5, high=1e-2),
        HyperparameterSpace('tau', 'loguniform', low=1e-4, high=0.1),
        HyperparameterSpace('batch_size', 'categorical', choices=[64, 128, 256, 512, 1024]),
        HyperparameterSpace('gamma', 'float', low=0.9, high=0.999),
        HyperparameterSpace('alpha', 'loguniform', low=0.01, high=1.0),
        HyperparameterSpace('policy_frequency', 'int', low=1, high=4),
        HyperparameterSpace('learning_starts', 'int', low=1000, high=10000),
    ]


if __name__ == '__main__':
    # Example usage
    print("TPE Optimizer - Example Usage")
    print("=" * 50)

    # Create a simple test function
    def rosenbrock(x, y):
        return -((1 - x) ** 2 + 100 * (y - x ** 2) ** 2)

    param_space = [
        HyperparameterSpace('x', 'float', low=-5, high=5),
        HyperparameterSpace('y', 'float', low=-5, high=5),
    ]

    optimizer = TPEOptimizer(param_space, n_startup_trials=5, seed=42)

    print("Running 30 optimization trials...")
    for i in range(30):
        params = optimizer.suggest()
        score = rosenbrock(params['x'], params['y'])
        optimizer.observe(params, score)

        if (i + 1) % 10 == 0:
            best_params, best_score = optimizer.get_best()
            print(f"Trial {i+1}: Best score = {best_score:.4f}, x = {best_params['x']:.4f}, y = {best_params['y']:.4f}")

    print("\nFinal Results:")
    best_params, best_score = optimizer.get_best()
    print(f"Best parameters: {best_params}")
    print(f"Best score: {best_score}")
    print(f"True optimum: x=1, y=1, score=0")

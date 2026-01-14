# TPE Hyperparameter Optimization

This folder contains implementations of Tree-structured Parzen Estimator (TPE) optimization for finding optimal hyperparameters for PPO and SAC algorithms on the KUKA robot joint control task.

## Overview

### What is TPE?

Tree-structured Parzen Estimator (TPE) is a sequential model-based optimization (SMBO) algorithm that models the conditional probability P(x|y) instead of P(y|x) as in traditional Bayesian optimization. This approach is particularly effective for hyperparameter optimization.

### How TPE Works

1. **Observation Collection**: Sample hyperparameters and evaluate them by training the RL agent for a fixed number of steps (50,000 timesteps).

2. **Splitting Observations**: Divide all observations into two groups based on a quantile threshold (gamma = 0.25):
   - **l(x)**: Density of hyperparameters that led to good results (top 25% of rewards)
   - **g(x)**: Density of hyperparameters that led to poor results (bottom 75% of rewards)

3. **Fitting KDEs**: Fit separate Kernel Density Estimators (KDE) to each group:
   - l(x) models where good hyperparameters tend to be
   - g(x) models where all hyperparameters tend to be

4. **Acquisition Function**: Sample new candidates by maximizing l(x)/g(x), which is proportional to the Expected Improvement (EI). This favors regions where good results are likely but have been underexplored.

5. **Iterate**: Train with the suggested hyperparameters, observe the result, and repeat.

### Mathematical Foundation

The TPE algorithm optimizes the Expected Improvement (EI):

```
EI(x) proportional to l(x) / g(x)
```

Where:
- `l(x)` = P(x | y < y*) - density estimate of hyperparameters with good performance
- `g(x)` = P(x | y >= y*) - density estimate of hyperparameters with poor performance
- `y*` = performance threshold (gamma quantile of observed values)

By sampling from l(x) and selecting candidates that maximize l(x)/g(x), TPE efficiently explores the hyperparameter space.

## Files

| File | Description |
|------|-------------|
| `tpe_optimizer.py` | Core TPE implementation with KDE fitting and acquisition function |
| `optimize_ppo.py` | TPE optimization script for PPO hyperparameters |
| `optimize_sac.py` | TPE optimization script for SAC hyperparameters |

## Hyperparameter Search Spaces

### PPO Hyperparameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `learning_rate` | log-uniform | [1e-6, 1e-3] | Learning rate for Adam optimizer |
| `num_steps` | int | [256, 4096] | Steps per environment per rollout |
| `num_minibatches` | categorical | {4, 8, 16, 32, 64} | Number of minibatches |
| `update_epochs` | int | [3, 20] | PPO update epochs per batch |
| `gamma` | float | [0.9, 0.999] | Discount factor |
| `gae_lambda` | float | [0.8, 0.99] | GAE lambda for advantage estimation |
| `clip_coef` | float | [0.05, 0.3] | PPO clipping coefficient |
| `ent_coef` | log-uniform | [1e-6, 0.1] | Entropy coefficient |
| `vf_coef` | float | [0.1, 1.0] | Value function loss weight |
| `max_grad_norm` | float | [0.1, 2.0] | Gradient clipping norm |

### SAC Hyperparameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `policy_lr` | log-uniform | [1e-5, 1e-2] | Actor network learning rate |
| `q_lr` | log-uniform | [1e-5, 1e-2] | Q-network learning rate |
| `tau` | log-uniform | [1e-4, 0.1] | Soft update coefficient |
| `batch_size` | categorical | {64, 128, 256, 512, 1024} | Minibatch size |
| `gamma` | float | [0.9, 0.999] | Discount factor |
| `alpha` | log-uniform | [0.01, 1.0] | Entropy regularization coefficient |
| `policy_frequency` | int | [1, 4] | Policy update frequency |
| `learning_starts` | int | [1000, 10000] | Timesteps before learning begins |

## Usage

### Optimize PPO Hyperparameters

```bash
python optimize_ppo.py --n-trials 50 --timesteps 50000 --seed 42 --verbose
```

### Optimize SAC Hyperparameters

```bash
python optimize_sac.py --n-trials 50 --timesteps 50000 --seed 42 --verbose
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--n-trials` | 50 | Number of hyperparameter configurations to try |
| `--timesteps` | 50000 | Training timesteps per trial |
| `--seed` | 42 | Random seed for reproducibility |
| `--output` | `*_optimization_results.json` | Output file for results |
| `--verbose` | False | Print detailed progress |

## Output

Results are saved in JSON format containing:
- All tried hyperparameter configurations
- Corresponding reward scores
- Best hyperparameters found
- Best reward achieved
- Parameter space definition

Example output structure:
```json
{
  "observations": [
    {"learning_rate": 0.0001, "gamma": 0.99, ...},
    ...
  ],
  "scores": [-5.2, -3.1, ...],
  "best_params": {"learning_rate": 0.0003, ...},
  "best_score": -1.5,
  "n_trials": 50,
  "param_space": [...]
}
```

## Algorithm Details

### Startup Phase
For the first `n_startup_trials` (default: 10), hyperparameters are sampled uniformly at random. This ensures diversity before the TPE model has enough data to make informed suggestions.

### KDE Bandwidth Selection
Kernel Density Estimation uses Scott's rule for bandwidth selection, which adapts to the data dimensionality and sample size:
```
bandwidth = n^(-1/(d+4)) * std
```

### Candidate Selection
At each iteration after startup:
1. Sample `n_ei_candidates` (default: 24) candidates from l(x)
2. Evaluate l(x)/g(x) for each candidate
3. Select the candidate with the highest acquisition value

### Performance Evaluation
Each hyperparameter configuration is evaluated by:
1. Training for 50,000 timesteps
2. Recording episodic rewards throughout training
3. Computing mean reward over the last 10 episodes as the objective

## Tips for Best Results

1. **More trials = better results**: 50 trials is a reasonable default, but 100+ trials will generally find better hyperparameters.

2. **Seed variation**: Each trial uses a different random seed (base_seed + trial_number) to reduce variance in evaluation.

3. **Computational resources**: GPU acceleration significantly speeds up training. Each PPO trial takes ~1-2 minutes on GPU, SAC trials take ~2-3 minutes.

4. **Interpreting results**: Look for patterns in good hyperparameters - they often cluster in specific regions of the search space.

## References

- Bergstra, J., Bardenet, R., Bengio, Y., & Kegl, B. (2011). Algorithms for Hyper-Parameter Optimization. NIPS.
- Bergstra, J., Yamins, D., & Cox, D. D. (2013). Making a Science of Model Search: Hyperparameter Optimization in Hundreds of Dimensions for Vision Architectures. ICML.

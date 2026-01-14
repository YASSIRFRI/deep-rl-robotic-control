# PPO vs SAC Algorithm Comparison Guide

This guide explains how to train and compare PPO (Proximal Policy Optimization) and SAC (Soft Actor-Critic) algorithms on the KUKA robot joint control task.

## Quick Start

### Option 1: Automated Pipeline (Recommended)
Train both algorithms and generate comparison in one command:

```bash
python train_and_compare.py --ppo-timesteps 1000000 --sac-timesteps 1000000 --eval-episodes 50
```

This will:
1. Train PPO for 1M timesteps
2. Train SAC for 1M timesteps
3. Evaluate both algorithms for 50 episodes
4. Generate comparison plots and save results

### Option 2: Manual Training

**Train PPO:**
```bash
python train_ppo.py --total-timesteps 1000000 --learning-rate 1e-5 --num-envs 1
```

**Train SAC:**
```bash
python train_sac.py --total-timesteps 1000000 --policy-lr 3e-4 --q-lr 3e-4
```

**Compare Results:**
```bash
python compare_algorithms.py --num-episodes 50 --deterministic --plot --save-results
```

---

## Algorithm Overview

### PPO (Proximal Policy Optimization)
- **Type:** On-policy, policy gradient
- **Key Features:**
  - Uses clipped surrogate objective
  - GAE (Generalized Advantage Estimation)
  - Multiple epochs of updates per batch
  - Shared network for policy and value function

- **Advantages:**
  - Sample efficient for on-policy methods
  - Stable training with clipping
  - Good for continuous control

- **Hyperparameters:**
  - Learning rate: 1e-5
  - Batch size: 2048 (1 env × 2048 steps)
  - Update epochs: 10
  - Clip coefficient: 0.1
  - GAE lambda: 0.95

### SAC (Soft Actor-Critic)
- **Type:** Off-policy, actor-critic
- **Key Features:**
  - Twin Q-networks (reduces overestimation)
  - Entropy regularization (encourages exploration)
  - Automatic temperature tuning
  - Replay buffer for off-policy learning

- **Advantages:**
  - Very sample efficient
  - Robust exploration via entropy
  - Handles continuous actions well

- **Hyperparameters:**
  - Policy learning rate: 3e-4
  - Q-network learning rate: 3e-4
  - Batch size: 256
  - Replay buffer: 1M transitions
  - Tau (soft update): 0.005
  - Auto-tuned entropy coefficient

---

## File Structure

```
two-link-planar/
├── train_ppo.py              # PPO training script
├── train_sac.py              # SAC training script
├── evaluate.py               # Evaluation script (supports both algorithms)
├── compare_algorithms.py     # Comparison & visualization script
├── train_and_compare.py      # Automated pipeline
├── kuka_env.py              # KUKA robot environment
├── models/                   # Saved models directory
│   ├── best_model.pt        # Best PPO model
│   ├── best_model_sac.pt    # Best SAC model
│   ├── final_model.pt       # Final PPO model
│   └── final_model_sac.pt   # Final SAC model
└── ALGORITHM_COMPARISON_GUIDE.md  # This file
```

---

## Training Details

### Training PPO

**Basic usage:**
```bash
python train_ppo.py
```

**With custom parameters:**
```bash
python train_ppo.py \
  --total-timesteps 2000000 \
  --learning-rate 3e-4 \
  --num-envs 4 \
  --num-steps 2048 \
  --update-epochs 10 \
  --batch-size 8192
```

**Resume from checkpoint:**
```bash
python train_ppo.py --resume-from models/checkpoint_100.pt
```

**Key arguments:**
- `--total-timesteps`: Total training timesteps (default: 1M)
- `--learning-rate`: Learning rate (default: 1e-5)
- `--num-envs`: Number of parallel environments (default: 1)
- `--num-steps`: Steps per environment per rollout (default: 2048)
- `--update-epochs`: PPO update epochs (default: 10)
- `--clip-coef`: PPO clip coefficient (default: 0.1)

### Training SAC

**Basic usage:**
```bash
python train_sac.py
```

**With custom parameters:**
```bash
python train_sac.py \
  --total-timesteps 2000000 \
  --policy-lr 3e-4 \
  --q-lr 3e-4 \
  --batch-size 256 \
  --buffer-size 1000000 \
  --learning-starts 5000
```

**Resume from checkpoint:**
```bash
python train_sac.py --resume-from models/checkpoint_sac_50000.pt
```

**Key arguments:**
- `--total-timesteps`: Total training timesteps (default: 1M)
- `--policy-lr`: Actor learning rate (default: 3e-4)
- `--q-lr`: Critic learning rate (default: 3e-4)
- `--batch-size`: Batch size for updates (default: 256)
- `--buffer-size`: Replay buffer size (default: 1M)
- `--learning-starts`: Steps before learning starts (default: 5000)
- `--autotune`: Auto-tune entropy coefficient (default: True)

---

## Evaluation

### Evaluate PPO Model
```bash
python evaluate.py \
  --algorithm ppo \
  --model-path models/best_model.pt \
  --num-episodes 10 \
  --deterministic \
  --render
```

### Evaluate SAC Model
```bash
python evaluate.py \
  --algorithm sac \
  --model-path models/best_model_sac.pt \
  --num-episodes 10 \
  --deterministic \
  --render
```

**Arguments:**
- `--algorithm`: Algorithm type (`ppo` or `sac`)
- `--model-path`: Path to model checkpoint
- `--num-episodes`: Number of evaluation episodes
- `--deterministic`: Use deterministic actions (mean policy)
- `--render`: Visualize in PyBullet GUI
- `--seed`: Random seed for reproducibility

---

## Comparison & Analysis

### Generate Comparison Report

```bash
python compare_algorithms.py \
  --ppo-model models/best_model.pt \
  --sac-model models/best_model_sac.pt \
  --num-episodes 50 \
  --deterministic \
  --plot \
  --save-results
```

**Output:**
1. **Console output:** Detailed comparison metrics
2. **comparison_plots.png:** 4 visualization plots:
   - Episode reward distribution
   - Rewards over time
   - Episode length distribution
   - Key metrics comparison
3. **comparison_results.json:** Full results in JSON format

**Metrics Compared:**
- Mean/Std/Median reward
- Success rate
- Mean episode length
- Mean final distance to target
- Reward range (min/max)

---

## Understanding the Results

### Success Metrics
- **Success Rate:** % of episodes where robot reaches target (distance < 0.05)
- **Mean Reward:** Average cumulative reward per episode
- **Mean Final Distance:** Average distance to target at episode end

### Expected Performance

**PPO typically shows:**
- More stable learning curve
- Good sample efficiency for on-policy
- May plateau earlier than SAC
- Better suited for simpler tasks

**SAC typically shows:**
- Higher sample efficiency
- Better exploration via entropy
- May achieve higher final performance
- More robust to hyperparameters

### When to Use Each Algorithm

**Use PPO when:**
- You need stability and predictability
- On-policy learning is acceptable
- You have moderate computational resources
- The task has clear reward structure

**Use SAC when:**
- You need maximum sample efficiency
- Off-policy learning is beneficial
- You have replay buffer memory
- Task requires exploration

---

## Hyperparameter Tuning

### PPO Tuning Tips
1. **Learning rate:** Start with 1e-5, increase to 3e-4 for faster convergence
2. **Num envs:** Use 4-8 parallel envs for better sampling
3. **Clip coefficient:** 0.1-0.2 works well for most tasks
4. **Update epochs:** 10-20 for good policy updates

### SAC Tuning Tips
1. **Learning rates:** 3e-4 is a good default for both actor and critic
2. **Batch size:** 256-512 for stable learning
3. **Buffer size:** 1M is usually sufficient
4. **Tau:** 0.005 for soft updates (slower is more stable)
5. **Alpha:** Use autotune for automatic entropy adjustment

---

## Troubleshooting

### Training Issues

**PPO not learning:**
- Increase learning rate
- Reduce clip coefficient
- Increase number of environments
- Check reward scaling

**SAC not learning:**
- Ensure learning_starts is not too high
- Check replay buffer is filling
- Verify batch size is reasonable
- Try adjusting entropy coefficient

**Both algorithms failing:**
- Check environment rewards are reasonable
- Verify observation/action spaces
- Check for NaN values in gradients
- Reduce learning rates

### Common Errors

**CUDA out of memory:**
- Reduce batch size
- Reduce number of environments (PPO)
- Use CPU instead: remove `--cuda` flag

**Import errors:**
- Install requirements: `pip install -r requirements.txt`
- Ensure pybullet, torch, gymnasium are installed

---

## Advanced Usage

### Custom Training Pipeline

```python
# Example: Train with custom evaluation callback
import train_sac
import evaluate

# Train SAC
args = train_sac.parse_args()
# ... modify args as needed
# ... run training

# Evaluate periodically
for checkpoint in checkpoints:
    results = evaluate.evaluate(agent, env, num_episodes=10)
    print(f"Checkpoint {checkpoint}: {results['mean_reward']}")
```

### Hyperparameter Sweep

```bash
# Test different learning rates for SAC
for lr in 1e-4 3e-4 1e-3; do
  python train_sac.py --policy-lr $lr --exp-name sac_lr_$lr
done

# Compare all models
python compare_algorithms.py \
  --sac-model models/best_model_sac_lr_1e-4.pt \
  # ... add other models
```

---

## References

### Papers
- **PPO:** [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **SAC:** [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL](https://arxiv.org/abs/1801.01290)

### Implementations
- Based on [CleanRL](https://github.com/vwxyzjn/cleanrl) implementations
- Uses PyTorch for neural networks
- Uses PyBullet for physics simulation

---

## Tips for Best Results

1. **Train for sufficient time:** 1M timesteps minimum, 2-3M recommended
2. **Use multiple seeds:** Train with seeds 1, 2, 3 for robust comparison
3. **Evaluate with deterministic=True:** For fair comparison
4. **Monitor training:** Check logs every 10-50K steps
5. **Save checkpoints:** Periodic saves allow recovery from failures
6. **Compare on same tasks:** Use same seed for evaluation episodes

---

## Next Steps

After comparing PPO and SAC:

1. **Analyze results:** Which performs better on your task?
2. **Tune hyperparameters:** Fine-tune the winner
3. **Try ensemble:** Combine both policies
4. **Domain randomization:** Test robustness
5. **Deploy:** Use best model for real robot (if applicable)

For questions or issues, check the main README.md or examine the source code.

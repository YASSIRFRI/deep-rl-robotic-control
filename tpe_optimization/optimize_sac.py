import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.normal import Normal

from tpe_optimizer import TPEOptimizer, create_sac_param_space
from kuka_env import KukaJointControlEnv


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""

    def __init__(self, buffer_size, obs_shape, action_shape, device):
        self.buffer_size = buffer_size
        self.ptr = 0
        self.size = 0

        self.observations = np.zeros((buffer_size, obs_shape), dtype=np.float32)
        self.next_observations = np.zeros((buffer_size, obs_shape), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_shape), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, 1), dtype=np.float32)
        self.dones = np.zeros((buffer_size, 1), dtype=np.float32)

        self.device = device

    def add(self, obs, next_obs, action, reward, done):
        self.observations[self.ptr] = obs
        self.next_observations[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)

        return dict(
            observations=torch.FloatTensor(self.observations[idxs]).to(self.device),
            next_observations=torch.FloatTensor(self.next_observations[idxs]).to(self.device),
            actions=torch.FloatTensor(self.actions[idxs]).to(self.device),
            rewards=torch.FloatTensor(self.rewards[idxs]).to(self.device),
            dones=torch.FloatTensor(self.dones[idxs]).to(self.device),
        )


LOG_STD_MAX = 2
LOG_STD_MIN = -20


class Actor(nn.Module):
    """SAC Actor network with squashed Gaussian policy."""

    def __init__(self, obs_shape, action_shape, action_scale, action_bias):
        super().__init__()
        self.fc1 = layer_init(nn.Linear(obs_shape, 256))
        self.fc2 = layer_init(nn.Linear(256, 256))
        self.fc_mean = layer_init(nn.Linear(256, action_shape), std=0.01)
        self.fc_logstd = layer_init(nn.Linear(256, action_shape), std=0.01)

        # action rescaling
        self.register_buffer("action_scale", torch.tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor(action_bias, dtype=torch.float32))

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


class QNetwork(nn.Module):
    """Q-value network for SAC."""

    def __init__(self, obs_shape, action_shape):
        super().__init__()
        self.fc1 = layer_init(nn.Linear(obs_shape + action_shape, 256))
        self.fc2 = layer_init(nn.Linear(256, 256))
        self.fc3 = layer_init(nn.Linear(256, 1), std=1.0)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def make_env(seed, idx):
    """Create environment factory."""
    def thunk():
        env = KukaJointControlEnv(render_mode=None)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env
    return thunk


def train_sac_with_params(
    params: dict,
    total_timesteps: int = 50000,
    seed: int = 42,
    device: str = "cuda",
    verbose: bool = False
) -> float:
    """
    Train SAC with given hyperparameters and return mean reward.

    Args:
        params: Dictionary of hyperparameters
        total_timesteps: Number of timesteps to train for
        seed: Random seed
        device: Device to train on ('cuda' or 'cpu')
        verbose: Whether to print training progress

    Returns:
        Mean episodic reward over the last 10 episodes
    """
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Extract hyperparameters
    policy_lr = params['policy_lr']
    q_lr = params['q_lr']
    tau = params['tau']
    batch_size = params['batch_size']
    gamma = params['gamma']
    alpha = params['alpha']
    policy_frequency = params['policy_frequency']
    learning_starts = params['learning_starts']

    # Fixed parameters
    buffer_size = 100000  # Smaller buffer for 50k steps
    target_network_frequency = 1
    autotune = False  # Use fixed alpha from hyperparameters

    # Create environment
    env = make_env(seed, 0)()

    obs_shape = np.array(env.observation_space.shape).prod()
    action_shape = np.prod(env.action_space.shape)

    # Action rescaling
    action_high = env.action_space.high
    action_low = env.action_space.low
    action_scale = (action_high - action_low) / 2.0
    action_bias = (action_high + action_low) / 2.0

    # Networks
    actor = Actor(obs_shape, action_shape, action_scale, action_bias).to(device)
    qf1 = QNetwork(obs_shape, action_shape).to(device)
    qf2 = QNetwork(obs_shape, action_shape).to(device)
    qf1_target = QNetwork(obs_shape, action_shape).to(device)
    qf2_target = QNetwork(obs_shape, action_shape).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=q_lr)
    actor_optimizer = optim.Adam(actor.parameters(), lr=policy_lr)

    # Replay buffer
    rb = ReplayBuffer(buffer_size, obs_shape, action_shape, device)

    # Track episode rewards
    episode_rewards = deque(maxlen=10)

    # Training loop
    obs, _ = env.reset(seed=seed)
    episode_reward = 0
    episode_length = 0

    for global_step in range(total_timesteps):
        # Sample action
        if global_step < learning_starts:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action, _, _ = actor.get_action(torch.Tensor(obs).to(device))
                action = action.cpu().numpy()

        # Execute action
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        episode_reward += reward
        episode_length += 1

        # Store transition
        rb.add(obs, next_obs, action, reward, done)
        obs = next_obs

        # Episode end
        if done:
            episode_rewards.append(episode_reward)
            if verbose:
                print(f"Step {global_step}: Episode reward = {episode_reward:.2f}")

            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0

        # Training
        if global_step >= learning_starts and rb.size >= batch_size:
            data = rb.sample(batch_size)

            # Update Q-functions
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(data["next_observations"])
                qf1_next_target = qf1_target(data["next_observations"], next_state_actions)
                qf2_next_target = qf2_target(data["next_observations"], next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data["rewards"] + (1 - data["dones"]) * gamma * min_qf_next_target

            qf1_a_values = qf1(data["observations"], data["actions"])
            qf2_a_values = qf2(data["observations"], data["actions"])
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            # Update policy network
            if global_step % policy_frequency == 0:
                for _ in range(policy_frequency):
                    pi, log_pi, _ = actor.get_action(data["observations"])
                    qf1_pi = qf1(data["observations"], pi)
                    qf2_pi = qf2(data["observations"], pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

            # Update target networks
            if global_step % target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    env.close()

    # Return mean reward over last episodes
    if len(episode_rewards) > 0:
        return float(np.mean(episode_rewards))
    else:
        return -np.inf  # No episodes completed


def run_tpe_optimization(
    n_trials: int = 50,
    total_timesteps: int = 50000,
    seed: int = 42,
    output_file: str = "sac_optimization_results.json",
    verbose: bool = True
):
    """
    Run TPE optimization for SAC hyperparameters.

    Args:
        n_trials: Number of hyperparameter configurations to try
        total_timesteps: Training timesteps per trial
        seed: Random seed
        output_file: Path to save results
        verbose: Whether to print progress
    """
    print("=" * 60)
    print("TPE Optimization for SAC Hyperparameters")
    print("=" * 60)
    print(f"Number of trials: {n_trials}")
    print(f"Timesteps per trial: {total_timesteps}")
    print(f"Seed: {seed}")
    print("=" * 60)

    # Create TPE optimizer
    param_space = create_sac_param_space()
    optimizer = TPEOptimizer(
        param_space=param_space,
        gamma=0.25,  # Top 25% are considered "good"
        n_startup_trials=10,  # Random sampling for first 10 trials
        n_ei_candidates=24,
        seed=seed,
        minimize=False  # Maximize reward
    )

    best_reward = -np.inf
    best_params = None

    for trial in range(n_trials):
        print(f"\n--- Trial {trial + 1}/{n_trials} ---")

        # Get suggested hyperparameters
        params = optimizer.suggest()

        if verbose:
            print("Hyperparameters:")
            for key, value in params.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.6f}")
                else:
                    print(f"  {key}: {value}")

        # Train SAC with these parameters
        start_time = time.time()
        try:
            reward = train_sac_with_params(
                params=params,
                total_timesteps=total_timesteps,
                seed=seed + trial,  # Vary seed per trial
                verbose=False
            )
        except Exception as e:
            print(f"Error during training: {e}")
            reward = -np.inf

        elapsed = time.time() - start_time
        print(f"Mean reward: {reward:.2f} (took {elapsed:.1f}s)")

        # Record observation
        optimizer.observe(params, reward)

        # Track best
        if reward > best_reward:
            best_reward = reward
            best_params = params.copy()
            print(f"*** New best! ***")

        # Save intermediate results
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_file)
        optimizer.save_results(output_path)

    # Final summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"\nBest reward: {best_reward:.2f}")
    print("\nBest hyperparameters:")
    for key, value in best_params.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")

    print(f"\nResults saved to: {output_path}")

    return best_params, best_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TPE optimization for SAC hyperparameters")
    parser.add_argument("--n-trials", type=int, default=50,
                        help="Number of hyperparameter configurations to try")
    parser.add_argument("--timesteps", type=int, default=50000,
                        help="Training timesteps per trial")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--output", type=str, default="sac_optimization_results.json",
                        help="Output file for results")
    parser.add_argument("--verbose", action="store_true",
                        help="Print verbose output")

    args = parser.parse_args()

    run_tpe_optimization(
        n_trials=args.n_trials,
        total_timesteps=args.timesteps,
        seed=args.seed,
        output_file=args.output,
        verbose=args.verbose
    )

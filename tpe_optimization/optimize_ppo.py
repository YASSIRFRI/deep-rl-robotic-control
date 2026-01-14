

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
from torch.distributions.normal import Normal

from tpe_optimizer import TPEOptimizer, create_ppo_param_space
from kuka_env import KukaJointControlEnv


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """PPO Agent with actor-critic architecture."""

    def __init__(self, envs):
        super().__init__()
        obs_shape = np.array(envs.single_observation_space.shape).prod()
        action_shape = np.prod(envs.single_action_space.shape)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_shape, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_shape, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, action_shape), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_shape))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)

        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


def make_env(seed, idx):
    """Create environment factory."""
    def thunk():
        env = KukaJointControlEnv(render_mode=None)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env
    return thunk


def train_ppo_with_params(
    params: dict,
    total_timesteps: int = 50000,
    seed: int = 42,
    device: str = "cuda",
    verbose: bool = False
) -> float:
    """
    Train PPO with given hyperparameters and return mean reward.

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
    learning_rate = params['learning_rate']
    num_steps = params['num_steps']
    num_minibatches = params['num_minibatches']
    update_epochs = params['update_epochs']
    gamma = params['gamma']
    gae_lambda = params['gae_lambda']
    clip_coef = params['clip_coef']
    ent_coef = params['ent_coef']
    vf_coef = params['vf_coef']
    max_grad_norm = params['max_grad_norm']

    num_envs = 1
    batch_size = num_envs * num_steps

    # Ensure minibatch size is valid
    if batch_size < num_minibatches:
        num_minibatches = batch_size
    minibatch_size = batch_size // num_minibatches

    # Create environment
    envs = gym.vector.SyncVectorEnv([make_env(seed, 0)])

    # Create agent
    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    # Storage buffers
    obs = torch.zeros((num_steps, num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((num_steps, num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((num_steps, num_envs)).to(device)
    rewards = torch.zeros((num_steps, num_envs)).to(device)
    dones = torch.zeros((num_steps, num_envs)).to(device)
    values = torch.zeros((num_steps, num_envs)).to(device)

    # Training state
    global_step = 0
    next_obs, _ = envs.reset(seed=seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(num_envs).to(device)
    num_updates = total_timesteps // batch_size

    # Track episode rewards
    episode_rewards = deque(maxlen=10)

    for update in range(1, num_updates + 1):
        # Annealing learning rate
        frac = 1.0 - (update - 1.0) / num_updates
        lrnow = frac * learning_rate
        optimizer.param_groups[0]["lr"] = lrnow

        for step in range(num_steps):
            global_step += num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

            # Track episode rewards
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        episode_rewards.append(info['episode']['r'])
                        if verbose:
                            print(f"Step {global_step}: Episode reward = {info['episode']['r']:.2f}")

        # Compute advantages using GAE
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # Flatten batches
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # PPO update
        b_inds = np.arange(batch_size)
        for epoch in range(update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                # Entropy loss
                entropy_loss = entropy.mean()

                # Total loss
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

    envs.close()

    # Return mean reward over last episodes
    if len(episode_rewards) > 0:
        return float(np.mean(episode_rewards))
    else:
        return -np.inf  # No episodes completed


def run_tpe_optimization(
    n_trials: int = 50,
    total_timesteps: int = 50000,
    seed: int = 42,
    output_file: str = "ppo_optimization_results.json",
    verbose: bool = True
):
    """
    Run TPE optimization for PPO hyperparameters.

    Args:
        n_trials: Number of hyperparameter configurations to try
        total_timesteps: Training timesteps per trial
        seed: Random seed
        output_file: Path to save results
        verbose: Whether to print progress
    """
    print("=" * 60)
    print("TPE Optimization for PPO Hyperparameters")
    print("=" * 60)
    print(f"Number of trials: {n_trials}")
    print(f"Timesteps per trial: {total_timesteps}")
    print(f"Seed: {seed}")
    print("=" * 60)

    # Create TPE optimizer
    param_space = create_ppo_param_space()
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

        # Train PPO with these parameters
        start_time = time.time()
        try:
            reward = train_ppo_with_params(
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
    parser = argparse.ArgumentParser(description="TPE optimization for PPO hyperparameters")
    parser.add_argument("--n-trials", type=int, default=50,
                        help="Number of hyperparameter configurations to try")
    parser.add_argument("--timesteps", type=int, default=50000,
                        help="Training timesteps per trial")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--output", type=str, default="ppo_optimization_results.json",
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

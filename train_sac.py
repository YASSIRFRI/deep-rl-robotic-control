import argparse
import os
import random
import time
from distutils.util import strtobool
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.normal import Normal
from kuka_env import KukaJointControlEnv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),
        help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1,
        help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, cuda will be enabled by default")

    # Algorithm specific arguments
    parser.add_argument("--total-timesteps", type=int, default=1000000,
        help="total timesteps of the experiments")
    parser.add_argument("--buffer-size", type=int, default=int(1e6),
        help="the replay memory buffer size")
    parser.add_argument("--gamma", type=float, default=0.99,
        help="the discount factor gamma")
    parser.add_argument("--tau", type=float, default=0.005,
        help="target smoothing coefficient (default: 0.005)")
    parser.add_argument("--batch-size", type=int, default=256,
        help="the batch size of sample from the reply memory")
    parser.add_argument("--learning-starts", type=int, default=5000,
        help="timestep to start learning")
    parser.add_argument("--policy-lr", type=float, default=3e-4,
        help="the learning rate of the policy network optimizer")
    parser.add_argument("--q-lr", type=float, default=3e-4,
        help="the learning rate of the Q network network optimizer")
    parser.add_argument("--policy-frequency", type=int, default=2,
        help="the frequency of training policy (delayed)")
    parser.add_argument("--target-network-frequency", type=int, default=1,
        help="the frequency of updates for the target networks")
    parser.add_argument("--alpha", type=float, default=0.2,
        help="Entropy regularization coefficient.")
    parser.add_argument("--autotune", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="automatic tuning of the entropy coefficient")

    parser.add_argument("--max-episode-steps", type=int, default=1000,
        help="maximum steps per episode")

    parser.add_argument("--render", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="if toggled, the environment will render during training")

    parser.add_argument("--resume-from", type=str, default=None,
        help="path to checkpoint to resume training from")

    args = parser.parse_args()
    return args


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ReplayBuffer:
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
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)  # Sum over action dimension
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


class QNetwork(nn.Module):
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


def make_env(env_id, seed, idx, render_mode=None):
    def thunk():
        env = KukaJointControlEnv(render_mode=render_mode)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env
    return thunk


if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"Using device: {device}")

    # Environment setup
    render_mode = "human" if args.render else None
    env = make_env("KukaJointControl", args.seed, 0, render_mode=render_mode)()
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    obs_shape = np.array(env.observation_space.shape).prod()
    action_shape = np.prod(env.action_space.shape)

    # Action rescaling setup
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

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(actor.parameters(), lr=args.policy_lr)

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(env.action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    # Replay buffer
    rb = ReplayBuffer(
        args.buffer_size,
        obs_shape,
        action_shape,
        device
    )

    # Resume from checkpoint if specified
    if args.resume_from:
        if os.path.exists(args.resume_from):
            print(f"Loading checkpoint from {args.resume_from}")
            checkpoint = torch.load(args.resume_from, map_location=device)
            actor.load_state_dict(checkpoint['actor'])
            qf1.load_state_dict(checkpoint['qf1'])
            qf2.load_state_dict(checkpoint['qf2'])
            qf1_target.load_state_dict(checkpoint['qf1_target'])
            qf2_target.load_state_dict(checkpoint['qf2_target'])
            if args.autotune and 'log_alpha' in checkpoint:
                log_alpha.data = checkpoint['log_alpha']
            print("Checkpoint loaded successfully! Continuing training...")
        else:
            print(f"Warning: Checkpoint file {args.resume_from} not found. Starting from scratch.")

    # Training setup
    os.makedirs("models", exist_ok=True)
    best_mean_reward = -np.inf
    episode_rewards = deque(maxlen=10)

    print(f"Training for {args.total_timesteps} timesteps")
    print(f"Learning starts at {args.learning_starts} timesteps")
    print(f"Batch size: {args.batch_size}")
    print("-" * 60)

    # Start training
    start_time = time.time()
    obs, _ = env.reset(seed=args.seed)
    episode_reward = 0
    episode_length = 0

    for global_step in range(args.total_timesteps):
        # Sample action
        if global_step < args.learning_starts:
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

            if global_step % 100 == 0 or len(episode_rewards) == 10:
                mean_reward = np.mean(episode_rewards)
                print(f"Step {global_step}/{args.total_timesteps} | "
                      f"Episode reward: {episode_reward:.2f} | "
                      f"Mean reward (10 eps): {mean_reward:.2f} | "
                      f"Episode length: {episode_length}")

                # Save best model
                if mean_reward > best_mean_reward:
                    best_mean_reward = mean_reward
                    checkpoint = {
                        'actor': actor.state_dict(),
                        'qf1': qf1.state_dict(),
                        'qf2': qf2.state_dict(),
                        'qf1_target': qf1_target.state_dict(),
                        'qf2_target': qf2_target.state_dict(),
                    }
                    if args.autotune:
                        checkpoint['log_alpha'] = log_alpha.data
                    torch.save(checkpoint, "models/best_model_sac.pt")
                    print(f"New best model saved! Mean reward: {best_mean_reward:.2f}")

            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0

        # Training
        if global_step >= args.learning_starts:
            data = rb.sample(args.batch_size)

            # Update Q-functions
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(data["next_observations"])
                qf1_next_target = qf1_target(data["next_observations"], next_state_actions)
                qf2_next_target = qf2_target(data["next_observations"], next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data["rewards"] + (1 - data["dones"]) * args.gamma * min_qf_next_target

            qf1_a_values = qf1(data["observations"], data["actions"])
            qf2_a_values = qf2(data["observations"], data["actions"])
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            # Update policy network
            if global_step % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
                    pi, log_pi, _ = actor.get_action(data["observations"])
                    qf1_pi = qf1(data["observations"], pi)
                    qf2_pi = qf2(data["observations"], pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    # Update entropy coefficient
                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(data["observations"])
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # Update target networks
            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

        # Save periodic checkpoints
        if global_step > 0 and global_step % 50000 == 0:
            checkpoint = {
                'actor': actor.state_dict(),
                'qf1': qf1.state_dict(),
                'qf2': qf2.state_dict(),
                'qf1_target': qf1_target.state_dict(),
                'qf2_target': qf2_target.state_dict(),
            }
            if args.autotune:
                checkpoint['log_alpha'] = log_alpha.data
            torch.save(checkpoint, f"models/checkpoint_sac_{global_step}.pt")
            print(f"Checkpoint saved at step {global_step}")

    # Save final model
    checkpoint = {
        'actor': actor.state_dict(),
        'qf1': qf1.state_dict(),
        'qf2': qf2.state_dict(),
        'qf1_target': qf1_target.state_dict(),
        'qf2_target': qf2_target.state_dict(),
    }
    if args.autotune:
        checkpoint['log_alpha'] = log_alpha.data
    torch.save(checkpoint, "models/final_model_sac.pt")
    print(f"\nTraining complete! Total time: {(time.time() - start_time) / 60:.2f} minutes")

    env.close()

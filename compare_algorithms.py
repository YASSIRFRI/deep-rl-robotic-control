"""
Comparison script for PPO vs SAC on KUKA robot control task.
Evaluates both trained models and generates comparison metrics.
"""
import argparse
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
from pathlib import Path

from kuka_env import KukaJointControlEnv
from train_ppo import Agent as PPOAgent
from train_sac import Actor as SACAgent
import gymnasium as gym


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo-model", type=str, default="models/best_model.pt",
        help="path to the trained PPO model")
    parser.add_argument("--sac-model", type=str, default="models/best_model_sac.pt",
        help="path to the trained SAC model")
    parser.add_argument("--num-episodes", type=int, default=50,
        help="number of episodes to evaluate each algorithm")
    parser.add_argument("--render", action="store_true",
        help="whether to render the environment")
    parser.add_argument("--deterministic", action="store_true",
        help="whether to use deterministic actions")
    parser.add_argument("--seed", type=int, default=42,
        help="seed for evaluation")
    parser.add_argument("--save-results", action="store_true",
        help="save results to JSON file")
    parser.add_argument("--plot", action="store_true",
        help="generate comparison plots")
    return parser.parse_args()


def evaluate_algorithm(agent, env, algorithm, num_episodes=50, deterministic=False):
    """Evaluate a single algorithm."""
    print(f"\n{'='*60}")
    print(f"Evaluating {algorithm.upper()} for {num_episodes} episodes")
    print(f"{'='*60}")

    episode_rewards = []
    episode_lengths = []
    success_count = 0
    final_distances = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            with torch.no_grad():
                obs_tensor = torch.Tensor(obs).unsqueeze(0)

                if algorithm == "ppo":
                    if deterministic:
                        action = agent.actor_mean(obs_tensor).cpu().numpy()[0]
                    else:
                        action, _, _, _ = agent.get_action_and_value(obs_tensor)
                        action = action.cpu().numpy()[0]
                elif algorithm == "sac":
                    if deterministic:
                        _, _, action = agent.get_action(obs_tensor)
                        action = action.cpu().numpy()[0]
                    else:
                        action, _, _ = agent.get_action(obs_tensor)
                        action = action.cpu().numpy()[0]

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        final_distances.append(info['distance'])

        if info.get("is_success", False):
            success_count += 1

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{num_episodes} completed")

    results = {
        "algorithm": algorithm.upper(),
        "num_episodes": num_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "median_reward": float(np.median(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "success_rate": float(success_count / num_episodes),
        "mean_final_distance": float(np.mean(final_distances)),
        "std_final_distance": float(np.std(final_distances)),
        "episode_rewards": [float(r) for r in episode_rewards],
        "episode_lengths": [int(l) for l in episode_lengths],
        "final_distances": [float(d) for d in final_distances],
    }

    # Print summary
    print(f"\n{algorithm.upper()} Results:")
    print(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  Median Reward: {results['median_reward']:.2f}")
    print(f"  Reward Range: [{results['min_reward']:.2f}, {results['max_reward']:.2f}]")
    print(f"  Mean Episode Length: {results['mean_length']:.1f} ± {results['std_length']:.1f}")
    print(f"  Success Rate: {results['success_rate']*100:.1f}%")
    print(f"  Mean Final Distance: {results['mean_final_distance']:.4f} ± {results['std_final_distance']:.4f}")

    return results


def print_comparison(ppo_results, sac_results):
    """Print side-by-side comparison of both algorithms."""
    print(f"\n{'='*80}")
    print(f"COMPARISON: PPO vs SAC")
    print(f"{'='*80}")

    metrics = [
        ("Mean Reward", "mean_reward", ".2f"),
        ("Std Reward", "std_reward", ".2f"),
        ("Median Reward", "median_reward", ".2f"),
        ("Success Rate (%)", "success_rate", ".1f", 100),
        ("Mean Episode Length", "mean_length", ".1f"),
        ("Mean Final Distance", "mean_final_distance", ".4f"),
    ]

    print(f"{'Metric':<30} {'PPO':<15} {'SAC':<15} {'Winner':<15}")
    print("-" * 80)

    for metric in metrics:
        name = metric[0]
        key = metric[1]
        fmt = metric[2]
        multiplier = metric[3] if len(metric) > 3 else 1

        ppo_val = ppo_results[key] * multiplier
        sac_val = sac_results[key] * multiplier

        # Determine winner (higher is better for most metrics except distance)
        if "distance" in key.lower():
            winner = "PPO" if ppo_val < sac_val else "SAC"
        else:
            winner = "PPO" if ppo_val > sac_val else "SAC"

        if ppo_val == sac_val:
            winner = "Tie"

        print(f"{name:<30} {ppo_val:{fmt}}{' ':<11} {sac_val:{fmt}}{' ':<11} {winner:<15}")

    print("=" * 80)


def plot_comparison(ppo_results, sac_results, save_path="comparison_plots.png"):
    """Generate comparison plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Episode Rewards Distribution
    axes[0, 0].hist(ppo_results['episode_rewards'], bins=20, alpha=0.6, label='PPO', color='blue')
    axes[0, 0].hist(sac_results['episode_rewards'], bins=20, alpha=0.6, label='SAC', color='orange')
    axes[0, 0].set_xlabel('Episode Reward')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Episode Reward Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Episode Rewards Over Time
    axes[0, 1].plot(ppo_results['episode_rewards'], alpha=0.7, label='PPO', color='blue')
    axes[0, 1].plot(sac_results['episode_rewards'], alpha=0.7, label='SAC', color='orange')
    axes[0, 1].axhline(y=ppo_results['mean_reward'], color='blue', linestyle='--', alpha=0.5, label=f"PPO Mean: {ppo_results['mean_reward']:.2f}")
    axes[0, 1].axhline(y=sac_results['mean_reward'], color='orange', linestyle='--', alpha=0.5, label=f"SAC Mean: {sac_results['mean_reward']:.2f}")
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].set_title('Episode Rewards Over Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Episode Length Distribution
    axes[1, 0].hist(ppo_results['episode_lengths'], bins=20, alpha=0.6, label='PPO', color='blue')
    axes[1, 0].hist(sac_results['episode_lengths'], bins=20, alpha=0.6, label='SAC', color='orange')
    axes[1, 0].set_xlabel('Episode Length')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Episode Length Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Key Metrics Comparison
    metrics = ['Mean Reward', 'Success Rate (%)', 'Mean Length']
    ppo_vals = [ppo_results['mean_reward'], ppo_results['success_rate']*100, ppo_results['mean_length']]
    sac_vals = [sac_results['mean_reward'], sac_results['success_rate']*100, sac_results['mean_length']]

    x = np.arange(len(metrics))
    width = 0.35

    # Normalize for visualization
    ppo_normalized = [ppo_vals[0]/10, ppo_vals[1], ppo_vals[2]/10]
    sac_normalized = [sac_vals[0]/10, sac_vals[1], sac_vals[2]/10]

    axes[1, 1].bar(x - width/2, ppo_normalized, width, label='PPO', color='blue', alpha=0.7)
    axes[1, 1].bar(x + width/2, sac_normalized, width, label='SAC', color='orange', alpha=0.7)
    axes[1, 1].set_xlabel('Metrics')
    axes[1, 1].set_ylabel('Normalized Value')
    axes[1, 1].set_title('Key Metrics Comparison (Normalized)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(metrics, rotation=15)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # Add text with actual values
    for i, (p, s) in enumerate(zip(ppo_vals, sac_vals)):
        axes[1, 1].text(i - width/2, ppo_normalized[i], f'{p:.1f}', ha='center', va='bottom', fontsize=8)
        axes[1, 1].text(i + width/2, sac_normalized[i], f'{s:.1f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nComparison plots saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    args = parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create environment
    render_mode = "human" if args.render else None
    env = KukaJointControlEnv(render_mode=render_mode)

    results = {}

    # Evaluate PPO
    try:
        print("\n" + "="*60)
        print("Loading PPO Model")
        print("="*60)

        dummy_env = gym.vector.SyncVectorEnv([lambda: env])
        ppo_agent = PPOAgent(dummy_env).to(device)
        ppo_agent.load_state_dict(torch.load(args.ppo_model, map_location=device))
        ppo_agent.eval()
        print(f"Successfully loaded PPO model from {args.ppo_model}")

        results['ppo'] = evaluate_algorithm(
            ppo_agent, env, "ppo",
            num_episodes=args.num_episodes,
            deterministic=args.deterministic
        )
    except Exception as e:
        print(f"Error loading/evaluating PPO model: {e}")
        results['ppo'] = None

    # Evaluate SAC
    try:
        print("\n" + "="*60)
        print("Loading SAC Model")
        print("="*60)

        obs_shape = np.array(env.observation_space.shape).prod()
        action_shape = np.prod(env.action_space.shape)
        action_high = env.action_space.high
        action_low = env.action_space.low
        action_scale = (action_high - action_low) / 2.0
        action_bias = (action_high + action_low) / 2.0

        sac_agent = SACAgent(obs_shape, action_shape, action_scale, action_bias).to(device)
        checkpoint = torch.load(args.sac_model, map_location=device)
        if isinstance(checkpoint, dict) and 'actor' in checkpoint:
            sac_agent.load_state_dict(checkpoint['actor'])
        else:
            sac_agent.load_state_dict(checkpoint)
        sac_agent.eval()
        print(f"Successfully loaded SAC model from {args.sac_model}")

        results['sac'] = evaluate_algorithm(
            sac_agent, env, "sac",
            num_episodes=args.num_episodes,
            deterministic=args.deterministic
        )
    except Exception as e:
        print(f"Error loading/evaluating SAC model: {e}")
        results['sac'] = None

    env.close()

    # Generate comparison
    if results['ppo'] is not None and results['sac'] is not None:
        print_comparison(results['ppo'], results['sac'])

        if args.plot:
            plot_comparison(results['ppo'], results['sac'])

        if args.save_results:
            output_file = "comparison_results.json"
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {output_file}")
    else:
        print("\nCannot generate comparison - one or both models failed to load/evaluate")
        if results['ppo'] is None:
            print("  - PPO model: FAILED")
        if results['sac'] is None:
            print("  - SAC model: FAILED")

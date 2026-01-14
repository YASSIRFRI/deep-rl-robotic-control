"""
Parse and plot training logs from SAC/PPO training
"""

import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import argparse
from pathlib import Path


def parse_training_log(log_text):
    """
    Parse training log text to extract metrics

    Args:
        log_text: String containing training log output

    Returns:
        data: Dictionary with lists of metrics
    """
    data = {
        'steps': [],
        'episode_rewards': [],
        'mean_rewards': [],
        'episode_lengths': []
    }

    # Pattern to match log lines like:
    # Step 4999/100000 | Episode reward: -3840.41 | Mean reward (10 eps): -3150.53 | Episode length: 500
    pattern = r'Step (\d+)/\d+ \| Episode reward: ([-\d.]+) \| Mean reward \(\d+ eps\): ([-\d.]+) \| Episode length: (\d+)'

    matches = re.findall(pattern, log_text)

    for match in matches:
        step, episode_reward, mean_reward, episode_length = match
        data['steps'].append(int(step))
        data['episode_rewards'].append(float(episode_reward))
        data['mean_rewards'].append(float(mean_reward))
        data['episode_lengths'].append(int(episode_length))

    return data


def plot_training_curves(data, algorithm='SAC', save_path=None):
    """
    Plot training curves

    Args:
        data: Dictionary with training metrics
        algorithm: Algorithm name (for title)
        save_path: Path to save plot
    """
    steps = np.array(data['steps'])
    episode_rewards = np.array(data['episode_rewards'])
    mean_rewards = np.array(data['mean_rewards'])
    episode_lengths = np.array(data['episode_lengths'])

    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # Plot 1: Episode Rewards
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(steps, episode_rewards, 'b-', alpha=0.3, linewidth=0.5, label='Episode Reward')
    ax1.plot(steps, mean_rewards, 'r-', linewidth=2, label='Mean Reward (10 eps)')
    ax1.set_xlabel('Training Steps', fontsize=11)
    ax1.set_ylabel('Reward', fontsize=11)
    ax1.set_title(f'{algorithm} - Episode Rewards', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Reward Distribution Over Time
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(steps, episode_rewards, c=range(len(steps)), cmap='viridis',
                alpha=0.5, s=10)
    ax2.plot(steps, mean_rewards, 'r-', linewidth=2, label='Mean Reward')

    # Add trend line
    if len(steps) > 10:
        z = np.polyfit(steps, mean_rewards, 3)
        p = np.poly1d(z)
        ax2.plot(steps, p(steps), 'g--', linewidth=2, label='Trend', alpha=0.7)

    ax2.set_xlabel('Training Steps', fontsize=11)
    ax2.set_ylabel('Reward', fontsize=11)
    ax2.set_title(f'{algorithm} - Reward Progression', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    cbar = plt.colorbar(ax2.collections[0], ax=ax2, label='Training Progress')

    # Plot 3: Episode Lengths
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(steps, episode_lengths, 'g-', linewidth=1.5, alpha=0.7)
    ax3.set_xlabel('Training Steps', fontsize=11)
    ax3.set_ylabel('Episode Length', fontsize=11)
    ax3.set_title(f'{algorithm} - Episode Lengths', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Reward Improvement
    ax4 = fig.add_subplot(gs[1, 1])

    # Calculate rolling statistics
    window_size = max(10, len(mean_rewards) // 20)
    if len(mean_rewards) >= window_size:
        rolling_mean = np.convolve(mean_rewards, np.ones(window_size)/window_size, mode='valid')
        rolling_steps = steps[:len(rolling_mean)]

        ax4.plot(rolling_steps, rolling_mean, 'b-', linewidth=2, label=f'Rolling Mean ({window_size})')

    # Mark best performance
    best_idx = np.argmax(mean_rewards)
    best_step = steps[best_idx]
    best_reward = mean_rewards[best_idx]

    ax4.scatter([best_step], [best_reward], color='red', s=200, marker='*',
                label=f'Best: {best_reward:.2f} at step {best_step}', zorder=5)

    ax4.set_xlabel('Training Steps', fontsize=11)
    ax4.set_ylabel('Mean Reward', fontsize=11)
    ax4.set_title(f'{algorithm} - Learning Progress', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f'{algorithm} Training Curves', fontsize=14, fontweight='bold', y=0.98)

    # Print statistics
    print("\n" + "="*60)
    print(f"{algorithm} Training Statistics")
    print("="*60)
    print(f"Total Steps: {steps[-1]}")
    print(f"Episodes: {len(episode_rewards)}")
    print(f"\nReward Statistics:")
    print(f"  Initial Mean Reward: {mean_rewards[0]:.2f}")
    print(f"  Final Mean Reward: {mean_rewards[-1]:.2f}")
    print(f"  Best Mean Reward: {best_reward:.2f} (at step {best_step})")
    print(f"  Improvement: {mean_rewards[-1] - mean_rewards[0]:.2f}")
    print(f"  % Improvement: {((mean_rewards[-1] - mean_rewards[0]) / abs(mean_rewards[0]) * 100):.2f}%")
    print(f"\nEpisode Reward Statistics:")
    print(f"  Mean: {np.mean(episode_rewards):.2f}")
    print(f"  Std: {np.std(episode_rewards):.2f}")
    print(f"  Min: {np.min(episode_rewards):.2f}")
    print(f"  Max: {np.max(episode_rewards):.2f}")
    print(f"\nEpisode Length Statistics:")
    print(f"  Mean: {np.mean(episode_lengths):.2f}")
    print(f"  Min: {np.min(episode_lengths)}")
    print(f"  Max: {np.max(episode_lengths)}")
    print("="*60)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")

    plt.show()


def parse_log_file(file_path):
    """
    Parse a log file

    Args:
        file_path: Path to log file

    Returns:
        data: Parsed training data
    """
    with open(file_path, 'r') as f:
        log_text = f.read()

    return parse_training_log(log_text)


def main():
    parser = argparse.ArgumentParser(description='Plot training logs from SAC/PPO')
    parser.add_argument('--log-file', type=str, help='Path to log file')
    parser.add_argument('--log-text', type=str, help='Training log text (paste directly)')
    parser.add_argument('--algorithm', type=str, default='SAC',
                        choices=['SAC', 'PPO'],
                        help='Algorithm name for plot title')
    parser.add_argument('--save-path', type=str,
                        help='Path to save plot (default: training_curves_{algorithm}.png)')

    args = parser.parse_args()

    # Determine save path
    if args.save_path:
        save_path = args.save_path
    else:
        save_path = f'training_curves_{args.algorithm.lower()}.png'

    # Parse log
    if args.log_file:
        print(f"Parsing log file: {args.log_file}")
        data = parse_log_file(args.log_file)
    elif args.log_text:
        print("Parsing provided log text")
        data = parse_training_log(args.log_text)
    else:
        print("ERROR: Must provide either --log-file or --log-text")
        print("\nExample usage:")
        print('  python plot_training_logs.py --log-file training.log --algorithm SAC')
        print('  python plot_training_logs.py --log-text "Step 100/1000 | ..." --algorithm PPO')
        return

    if not data['steps']:
        print("ERROR: No training data found in log")
        print("Expected format: Step X/Y | Episode reward: Z | Mean reward (N eps): W | Episode length: L")
        return

    print(f"\nFound {len(data['steps'])} training steps")

    # Plot
    plot_training_curves(data, algorithm=args.algorithm, save_path=save_path)


if __name__ == "__main__":
    main()

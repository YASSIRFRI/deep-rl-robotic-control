"""
Helper script to train both PPO and SAC, then compare results.
This automates the full pipeline for algorithm comparison.
"""
import subprocess
import sys
import argparse
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Running: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} failed with error code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n✗ {description} interrupted by user")
        return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare PPO and SAC algorithms"
    )
    parser.add_argument("--skip-ppo", action="store_true",
        help="Skip PPO training (use existing model)")
    parser.add_argument("--skip-sac", action="store_true",
        help="Skip SAC training (use existing model)")
    parser.add_argument("--skip-comparison", action="store_true",
        help="Skip comparison step")
    parser.add_argument("--ppo-timesteps", type=int, default=1000000,
        help="Total timesteps for PPO training")
    parser.add_argument("--sac-timesteps", type=int, default=1000000,
        help="Total timesteps for SAC training")
    parser.add_argument("--eval-episodes", type=int, default=50,
        help="Number of episodes for evaluation")
    parser.add_argument("--seed", type=int, default=1,
        help="Random seed")
    parser.add_argument("--cuda", action="store_true", default=True,
        help="Use CUDA if available")
    return parser.parse_args()


def main():
    args = parse_args()

    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     PPO vs SAC Training & Comparison Pipeline            ║
    ║     KUKA Robot Joint Control Task                        ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    success_log = {
        "ppo_training": False,
        "sac_training": False,
        "comparison": False
    }

    # Train PPO
    if not args.skip_ppo:
        ppo_cmd = [
            sys.executable, "train_ppo.py",
            "--total-timesteps", str(args.ppo_timesteps),
            "--seed", str(args.seed),
        ]
        if args.cuda:
            ppo_cmd.append("--cuda")

        success_log["ppo_training"] = run_command(
            ppo_cmd,
            "Training PPO"
        )

        if not success_log["ppo_training"]:
            print("\n⚠ PPO training failed. Continuing with SAC...")
    else:
        print("\n⊘ Skipping PPO training (using existing model)")
        success_log["ppo_training"] = True  # Assume existing model is valid

    # Train SAC
    if not args.skip_sac:
        sac_cmd = [
            sys.executable, "train_sac.py",
            "--total-timesteps", str(args.sac_timesteps),
            "--seed", str(args.seed),
        ]
        if args.cuda:
            sac_cmd.append("--cuda")

        success_log["sac_training"] = run_command(
            sac_cmd,
            "Training SAC"
        )

        if not success_log["sac_training"]:
            print("\n⚠ SAC training failed. May not be able to compare...")
    else:
        print("\n⊘ Skipping SAC training (using existing model)")
        success_log["sac_training"] = True  # Assume existing model is valid

    # Compare algorithms
    if not args.skip_comparison:
        if success_log["ppo_training"] and success_log["sac_training"]:
            compare_cmd = [
                sys.executable, "compare_algorithms.py",
                "--num-episodes", str(args.eval_episodes),
                "--deterministic",
                "--plot",
                "--save-results",
                "--seed", str(args.seed),
            ]

            success_log["comparison"] = run_command(
                compare_cmd,
                "Comparing PPO vs SAC"
            )
        else:
            print("\n⚠ Skipping comparison - one or both training runs failed")
    else:
        print("\n⊘ Skipping comparison step")

    # Print final summary
    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"PPO Training:     {'✓ Success' if success_log['ppo_training'] else '✗ Failed/Skipped'}")
    print(f"SAC Training:     {'✓ Success' if success_log['sac_training'] else '✗ Failed/Skipped'}")
    print(f"Comparison:       {'✓ Success' if success_log['comparison'] else '✗ Failed/Skipped'}")
    print(f"{'='*60}")

    if success_log["comparison"]:
        print("\n✓ All steps completed successfully!")
        print("\nResults:")
        print("  - Comparison plots: comparison_plots.png")
        print("  - JSON results: comparison_results.json")
        print("  - PPO model: models/best_model.pt")
        print("  - SAC model: models/best_model_sac.pt")
    elif success_log["ppo_training"] and success_log["sac_training"]:
        print("\n⚠ Training completed but comparison failed")
        print("You can run comparison manually:")
        print("  python compare_algorithms.py --plot --save-results")
    else:
        print("\n⚠ Pipeline completed with errors")
        print("Check the logs above for details")

    print()


if __name__ == "__main__":
    main()

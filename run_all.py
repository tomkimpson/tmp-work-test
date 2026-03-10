import argparse
import os
import sys
import time


def normalize_model_name(name):
    """Prepend 'EleutherAI/' if the user passed a bare model name like 'pythia-14m'."""
    if "/" not in name:
        return f"EleutherAI/{name}"
    return name


def main():
    parser = argparse.ArgumentParser(description="Run Pythia bracket matching experiments")
    parser.add_argument("--models", nargs="+", default=["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"],
                        help="Model names to evaluate")
    parser.add_argument("--exp", nargs="+", type=int, default=[1, 2, 3],
                        help="Which experiments to run (1, 2, 3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Normalize model names: prepend "EleutherAI/" if no org prefix given
    args.models = [normalize_model_name(m) for m in args.models]

    # Create output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("=" * 60)
    print("Pythia Bracket Matching Investigation")
    print("=" * 60)
    print(f"Models: {args.models}")
    print(f"Experiments: {args.exp}")
    print(f"Seed: {args.seed}")
    print("=" * 60)

    if 1 in args.exp:
        print("\n" + "=" * 60)
        print("Experiment 1: Behavioral Evaluation")
        print("=" * 60)
        from experiments.exp1_behavioral import run_exp1
        start = time.time()
        run_exp1(models=args.models, seed=args.seed)
        print(f"Experiment 1 completed in {time.time() - start:.1f}s")

    if 2 in args.exp:
        print("\n" + "=" * 60)
        print("Experiment 2: Count-vs-Matching Disambiguation")
        print("=" * 60)
        from experiments.exp2_disambiguation import run_exp2
        start = time.time()
        run_exp2(models=args.models, seed=args.seed)
        print(f"Experiment 2 completed in {time.time() - start:.1f}s")

    if 3 in args.exp:
        print("\n" + "=" * 60)
        print("Experiment 3: Hidden-State Probing")
        print("=" * 60)
        from experiments.exp3_probing import run_exp3
        start = time.time()
        run_exp3(models=args.models, seed=args.seed)
        print(f"Experiment 3 completed in {time.time() - start:.1f}s")

    print("\n" + "=" * 60)
    print("All experiments complete!")
    print(f"Results saved to: results/")
    print(f"Figures saved to: figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()

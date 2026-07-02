"""
End-to-end pipeline runner.

Usage:
    python main.py            # run EDA + train/evaluate all models
    python main.py --tune     # also run hyperparameter tuning on Random Forest
"""
import argparse
import subprocess
import sys


def run(script):
    print(f"\n{'='*70}\nRunning {script}\n{'='*70}")
    result = subprocess.run([sys.executable, f"src/{script}"])
    if result.returncode != 0:
        sys.exit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Also run hyperparameter tuning")
    args = parser.parse_args()

    run("eda.py")
    run("train_models.py")
    if args.tune:
        run("hyperparameter_tuning.py")

    print("\nPipeline complete. See outputs/ for figures & metrics, models/ for saved models.")

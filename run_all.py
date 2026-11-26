"""Run the whole workflow in order.

    python run_all.py            # steps 0-3 (about 15-30 min on a laptop CPU)
    python run_all.py --with-fp  # also the first-principles MPC benchmark (slow, checkpointed)
    python run_all.py --skip-training  # use the trained model in results/

Each step is an ordinary script and can also be run on its own.
"""

import argparse
import subprocess
import sys
import time

STEPS = [
    ("00_operating_envelope.py", "steady operating map"),
    ("01_generate_data.py", "training, validation and test data"),
    ("02_train_rnn.py", "train and test the GRU surrogate"),
    ("03_closed_loop.py", "closed loop: PI baseline against GRU-MPC"),
]
FP_STEP = ("04_fp_mpc_benchmark.py", "first-principles MPC benchmark")


def run(script, label):
    print(f"\n=== {script}: {label} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, script], check=True)
    print(f"=== {script} finished in {time.time() - t0:.0f} s ===", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--skip-training", action="store_true", help="skip data generation and training"
    )
    parser.add_argument(
        "--with-fp", action="store_true", help="also run the slow first-principles MPC benchmark"
    )
    args = parser.parse_args()

    steps = list(STEPS)
    if args.skip_training:
        steps = [s for s in steps if s[0] not in ("01_generate_data.py", "02_train_rnn.py")]
    if args.with_fp:
        steps.append(FP_STEP)
    for script, label in steps:
        run(script, label)
    if args.with_fp:
        print(
            "\nIf the benchmark stopped at a checkpoint, run 04_fp_mpc_benchmark.py again to continue."
        )


if __name__ == "__main__":
    main()

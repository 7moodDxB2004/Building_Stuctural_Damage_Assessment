"""
SIMULATION ONLY - stands in for predict.py when the trained models aren't
available (for example, testing the dashboard on another computer).

It prints output in exactly the same format as predict.py, but the
predictions are made up from a hash of the image file. Never present these
as real results.
"""

import argparse
import hashlib
import random
import sys
import time

TASKS = [
    ("Scene level", ["Pixel", "Object", "Structure"]),
    ("Damage state", ["Damaged", "Undamaged"]),
    ("Spalling condition", ["Spalling", "Non-spalling"]),
    ("Material type", ["Steel", "Other"]),
    ("Collapse mode", ["Non-collapse", "Partial collapse", "Full collapse"]),
    ("Component type", ["Beam", "Column", "Wall", "Other"]),
    ("Damage level", ["No damage", "Minor", "Moderate", "Heavy"]),
    ("Damage type", ["No damage", "Flexural", "Shear", "Combined"]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--runs-dir", default="runs/default")
    args = p.parse_args()

    print("[SIMULATION] mock_predict.py - predictions below are NOT from the trained model")
    time.sleep(0.4)
    print("WARNING: All log messages before absl::InitializeLog() is called are written to STDERR")
    time.sleep(0.3)
    print("I0000 port.cc:153] oneDNN custom operations are on. You may see slightly different "
          "numerical results due to floating-point round-off errors.")
    time.sleep(0.5)
    print("I0000 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available "
          "CPU instructions in performance-critical operations.")
    time.sleep(0.6)
    for path in args.images:
        with open(path, "rb") as f:
            seed = int(hashlib.md5(f.read()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        print(f"\n{path}")
        sys.stdout.flush()
        time.sleep(0.5)
        for title, classes in TASKS:
            label = rng.choice(classes)
            conf = rng.uniform(1 / len(classes) + 0.05, 0.99)
            print(f"  {title:<20} {label:<18} ({conf:.0%})")
            sys.stdout.flush()
            time.sleep(0.12)


if __name__ == "__main__":
    main()

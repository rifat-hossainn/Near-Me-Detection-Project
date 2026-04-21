"""
dataset.py - Synthetic Dataset Generator
Near-Miss Accident Prediction System
"""

import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples=500, output_path="data.csv", seed=42):
    np.random.seed(seed)

    data = []

    # --- Safe driving scenarios (label=0) ---
    n_safe = int(n_samples * 0.55)

    # Safe: low speed + adequate distance + mild acceleration
    n1 = int(n_safe * 0.5)
    dist1   = np.random.uniform(20, 120, n1)
    speed1  = np.random.uniform(10, 60, n1)
    accel1  = np.random.uniform(-2, 2, n1)
    labels1 = np.zeros(n1, dtype=int)
    for d, s, a, l in zip(dist1, speed1, accel1, labels1):
        data.append([round(d,2), round(s,2), round(a,2), l])

    # Safe: moderate speed + good distance + gentle deceleration
    n2 = n_safe - n1
    dist2   = np.random.uniform(40, 150, n2)
    speed2  = np.random.uniform(40, 80, n2)
    accel2  = np.random.uniform(-3, 0, n2)   # gently braking
    labels2 = np.zeros(n2, dtype=int)
    for d, s, a, l in zip(dist2, speed2, accel2, labels2):
        data.append([round(d,2), round(s,2), round(a,2), l])

    # --- Near-miss risk scenarios (label=1) ---
    n_risk = n_samples - n_safe

    # Risk: high speed + close distance
    n3 = int(n_risk * 0.4)
    dist3   = np.random.uniform(2, 25, n3)
    speed3  = np.random.uniform(60, 120, n3)
    accel3  = np.random.uniform(-1, 5, n3)   # still accelerating or barely braking
    labels3 = np.ones(n3, dtype=int)
    for d, s, a, l in zip(dist3, speed3, accel3, labels3):
        data.append([round(d,2), round(s,2), round(a,2), l])

    # Risk: sudden heavy acceleration at close range
    n4 = int(n_risk * 0.35)
    dist4   = np.random.uniform(5, 40, n4)
    speed4  = np.random.uniform(30, 100, n4)
    accel4  = np.random.uniform(4, 10, n4)   # heavy acceleration
    labels4 = np.ones(n4, dtype=int)
    for d, s, a, l in zip(dist4, speed4, accel4, labels4):
        data.append([round(d,2), round(s,2), round(a,2), l])

    # Risk: borderline — moderate speed but very short stopping distance
    n5 = n_risk - n3 - n4
    dist5   = np.random.uniform(3, 18, n5)
    speed5  = np.random.uniform(20, 70, n5)
    accel5  = np.random.uniform(-1, 3, n5)
    labels5 = np.ones(n5, dtype=int)
    for d, s, a, l in zip(dist5, speed5, accel5, labels5):
        data.append([round(d,2), round(s,2), round(a,2), l])

    df = pd.DataFrame(data, columns=["distance", "speed", "acceleration", "label"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    df.to_csv(output_path, index=False)
    print(f"[dataset.py] Dataset saved → {output_path}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head(10))
    print("\nLabel distribution:")
    print(df["label"].value_counts())

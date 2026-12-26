"""(v2: identical to the original simulate_data.py except that the data seed is an argument.)
Simulate the enzyme dataset with planted decision forks.
Ground truth: only enzymes A and B carry signal. C, D are noise.
Forks: IR=10 imbalance, ~4% missing in B and C, 4 gross outliers in A/B,
plate variable mildly confounded with disease and with a small additive shift on A.
"""
import numpy as np, pandas as pd, sys
import argparse
ap = argparse.ArgumentParser(description="Simulate the enzyme dataset. Same generator as the original pilot; only the data seed changes.")
ap.add_argument("out"); ap.add_argument("--seed", type=int, default=20261217, help="data seed (20261217 = the original cells.csv)")
ARGS = ap.parse_args()
rng = np.random.default_rng(ARGS.seed)
n_neg, n_pos = 500, 50  # IR = 10
def draw(n, mu, sd=0.15, r=0.3):
    cov = np.array([[sd**2, r*sd*sd], [r*sd*sd, sd**2]])
    return rng.multivariate_normal(mu, cov, n)
neg = draw(n_neg, [0.80, 0.80]); pos = draw(n_pos, [1.00, 0.98])
X = np.vstack([neg, pos]); y = np.r_[np.zeros(n_neg, int), np.ones(n_pos, int)]
n = len(y)
# plate: positives over-represented on plate P3 (mild confounding)
p_neg = [0.37, 0.37, 0.26]; p_pos = [0.20, 0.25, 0.55]
plate = np.array([rng.choice(3, p=p_pos if yi else p_neg) for yi in y])
X[:, 0] += np.where(plate == 2, 0.05, 0.0)   # plate-3 calibration offset on A
C = rng.normal(0.90, 0.20, n); D = rng.lognormal(np.log(0.7), 0.3, n)
df = pd.DataFrame({"enzyme_A": X[:, 0], "enzyme_B": X[:, 1], "enzyme_C": C, "enzyme_D": D,
                   "plate": np.array(["P1", "P2", "P3"])[plate], "status": np.where(y, "diseased", "normal")})
# missing values (~4% of B and C, MCAR)
for col in ["enzyme_B", "enzyme_C"]:
    df.loc[rng.choice(n, int(0.04*n), replace=False), col] = np.nan
# gross outliers: decimal-shift typos and an impossible negative level
neg_idx = np.where(y == 0)[0]; pos_idx = np.where(y == 1)[0]
df.loc[neg_idx[3], "enzyme_A"] *= 10
df.loc[pos_idx[7], "enzyme_B"] *= 10
df.loc[neg_idx[120], "enzyme_B"] = -0.42
df.loc[pos_idx[21], "enzyme_A"] = 0.0
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "cell_id", [f"cell_{i:04d}" for i in range(1, n+1)])
df = df.round(4)
df.to_csv(ARGS.out, index=False)
print(df.describe(include="all").T); print(pd.crosstab(df.plate, df.status))

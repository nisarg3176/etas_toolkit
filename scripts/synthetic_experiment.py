import numpy as np, csv
from etas import simulate_catalog, ETASParameters
from etas.utils.transforms import LocalProjection

BASE = dict(mu=0.02, k=0.10, alpha=1.30, c=0.015, p=1.18,
            d=2.0, gamma=0.70, q=1.90, b_value=1.0, m_ref=2.5)
proj = LocalProjection(-117.0, 36.0)
rng = np.random.default_rng(0)
rows = []

for i in range(120):                      # 120 >= 100 catalogues
    pert = dict(BASE)
    pert["k"]     = BASE["k"]     * rng.uniform(0.7, 1.3)   # vary productivity
    pert["alpha"] = BASE["alpha"] * rng.uniform(0.85, 1.15) # vary mag-scaling
    pert["p"]     = BASE["p"]     * rng.uniform(0.95, 1.05) # vary Omori decay
    params = ETASParameters(**pert)
    cat = simulate_catalog(params, duration_days=3000.0,
                           region_km=(-80, 80, -80, 80), projection=proj,
                           m_c=2.5, mu_total=0.45, max_generations=30, seed=i).catalog
    rows.append([i, pert["k"], pert["alpha"], pert["p"], len(cat),
                 float(cat["magnitude"].max())])
    print(f"run {i:3d}  K={pert['k']:.3f} alpha={pert['alpha']:.3f} "
          f"p={pert['p']:.3f}  N={len(cat)}  Mmax={cat['magnitude'].max():.2f}")

with open("synthetic_experiment.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run","K","alpha","p","n_events","max_mag"]); w.writerows(rows)
print("wrote synthetic_experiment.csv")

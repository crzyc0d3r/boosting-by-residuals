"""Watch boosting improve tree by tree on a dummy 1-D dataset.

Run:  python demo.py
Produces stage-by-stage R^2 scores in the terminal and saves an incremental
fit plot to boosting_stages.png.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from boosting import ResidualBoostingRegressor


def make_dummy_data(n: int = 250, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0.0, 10.0, size=n))[:, None]
    y = X[:, 0] * np.sin(X[:, 0]) + rng.normal(0.0, 0.8, size=n)
    return X, y


def main() -> None:
    X, y = make_dummy_data()
    n_stages = 6

    model = ResidualBoostingRegressor(n_estimators=n_stages, max_depth=2)
    model.fit(X, y)

    print("R^2 as trees are added to the ensemble:")
    staged = list(model.staged_predict(X))
    for i, pred in enumerate(staged, start=1):
        print(f"  after tree {i}: R^2 = {r2_score(y, pred):.3f}")

    # bagging reference point
    forest = RandomForestRegressor(n_estimators=n_stages, max_depth=2,
                                   random_state=0).fit(X, y)
    print(f"\nBagging reference (random forest, same size/depth): "
          f"R^2 = {r2_score(y, forest.predict(X)):.3f}")
    print("Boosting wins here because each tree fixes the previous trees'"
          " errors\ninstead of averaging independently-grown trees.")

    # ---- incremental fit plot -------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed -- skipping the plot.")
        return

    grid = np.linspace(0, 10, 400)[:, None]
    staged_grid = list(model.staged_predict(grid))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, (i, pred) in zip(axes.ravel(), enumerate(staged_grid, start=1)):
        ax.scatter(X[:, 0], y, s=8, alpha=0.35, color="gray")
        ax.plot(grid[:, 0], pred, color="crimson", lw=2)
        r2 = r2_score(y, staged[i - 1])
        ax.set_title(f"{i} tree{'s' if i > 1 else ''}  (R$^2$={r2:.2f})")
    fig.suptitle("Boosting: each tree fits the residuals of the ensemble so far")
    fig.tight_layout()
    fig.savefig("boosting_stages.png", dpi=140)
    print("\nSaved incremental fit plot to boosting_stages.png")


if __name__ == "__main__":
    main()

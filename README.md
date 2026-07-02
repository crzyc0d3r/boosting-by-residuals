# boosting-by-residuals

A from-scratch implementation of the boosting idea using nothing but
`sklearn.tree.DecisionTreeRegressor`, so you can see exactly how one tree
"passes information" to the next.

## What it does

Boosting sounds mysterious until you see the loop:

1. Fit tree 1 on the data.
2. Compute the residuals `y − prediction`.
3. Fit tree 2 **on the residuals** — it learns only what tree 1 missed.
4. Repeat. The ensemble prediction is the **sum** of all tree predictions.

`ResidualBoostingRegressor` implements exactly that, and the demo prints the
R² score after every added tree so you can watch it climb (on the bundled
dummy dataset it moves roughly 0.65 → 0.80 → 0.88 → ... as trees are added),
then renders a 6-panel plot of the fit improving stage by stage.

Every boosting algorithm is a choice of three knobs, all visible in the code:

| Knob | This repo | XGBoost etc. |
| --- | --- | --- |
| How each tree is built | CART, `max_depth=2` | custom split criterion, regularization |
| How the next tree uses the ensemble | fit on residuals (squared-loss gradient) | fit on arbitrary loss gradients/hessians |
| How trees are weighted | constant `learning_rate` | shrinkage + leaf-wise weights |

## Code map

| File | Responsibility |
| --- | --- |
| `boosting.py` | `ResidualBoostingRegressor` — the fit-on-residuals loop, plus `staged_predict` to inspect the ensemble after each tree |
| `demo.py` | Generates a dummy 1-D dataset, prints stage-by-stage R², compares against a same-size random forest (bagging), saves `boosting_stages.png` |
| `requirements.txt` | numpy, scikit-learn, matplotlib |

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Output: per-tree R² in the terminal, a bagging comparison line, and
`boosting_stages.png` showing the fit tightening as trees are added.

## Why boosting usually beats bagging

Bagging grows independent trees on bootstrapped samples and averages them —
it reduces variance but every tree attacks the same problem. Boosting grows
trees **sequentially**, each one aimed at the current ensemble's mistakes, so
it reduces bias as well. That is why boosted trees dominate tabular ML.

This is a single-file teaching demo by design; for the real thing see
[scikit-learn's GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
and [XGBoost](https://github.com/dmlc/xgboost).

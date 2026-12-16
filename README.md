# Boosting regression trees by fitting residuals

Fit a sequence of `sklearn.tree.DecisionTreeRegressor` models, one
tree at a time. Inspect how fitting each tree to the remaining errors
changes the ensemble's predictions.

## What it does

Start with a prediction of zero. At stage $`m`$, fit the next tree
$`h_m`$ to the residuals and add its predictions scaled by the learning rate $`\eta`$.

```math
r_{i,m}=y_i-F_{m-1}(x_i),\qquad F_m(x)=F_{m-1}(x)+\eta h_m(x)
```

The first tree therefore fits the original targets. Every subsequent
tree sees the errors left by the preceding ensemble.

The demo uses the default learning rate of 1. It prints the training R²
after each tree and renders the six stages side by side.

Three choices determine how the ensemble updates.

| Knob | This repo | XGBoost etc. |
| --- | --- | --- |
| How each tree is built | CART, `max_depth=2` | custom split criterion, regularization |
| How the next tree uses the ensemble | fit on residuals (squared-loss gradient) | fit on arbitrary loss gradients/hessians |
| How trees are weighted | constant `learning_rate` | shrinkage + leaf-wise weights |

![Boosting regression trees by fitting residuals workflow from Training features and target to Return the ensemble prediction](docs/architecture.svg)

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

## How to read the bagging comparison

The random forest averages independent trees, while each boosting stage
depends on the errors of all earlier stages. The script evaluates both
on the training data. Use a separate test set to compare generalization.

For other implementations, see
[scikit-learn's GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
and [XGBoost](https://github.com/dmlc/xgboost).

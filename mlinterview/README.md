# mlinterview

Classic-ML interview questions turned into small, tested code. Every claim in a
model answer is a test you can run, on synthetic data where the ground truth is known.

| # | Question | Module | Tests |
|---|----------|--------|-------|
| 1 | Only 5 % of the sample is signal — what do you do? | `imbalance.py` | `tests/test_imbalance.py` |
| 2 | Client needs an interpretable price model — which architecture? | `interpretable.py` | `tests/test_interpretable.py` |
| 5 | Many candidate features — how do you triage them quickly? | `feature_selection.py` | `tests/test_feature_selection.py` |

(The LLM questions — more data, hyperparameters, RAG evaluation — live in the sibling `LLMandRAG` project.)

## Run

```bash
pip install -e ".[dev]"
pytest                      # 64 tests, ~40 s
python -m mlinterview all   # prints the numbers behind each answer (or: imbalance | interpretable | selection)
```

## What the tests demonstrate

* **Q1** — accuracy of "predict nothing" is 95 %; class weights and resampling raise recall but
  leave PR-AUC unchanged and distort probabilities (fixed by prior correction); the cost-based
  threshold cuts expected cost by >40 %; oversampling *before* the split inflates CV PR-AUC from
  ~0.14 to ~0.96; IsolationForest finds heavy-tailed events a linear model cannot.
* **Q2** — a spline GAM decomposes each price exactly (`base + Σ effects`); monotone boosting
  never violates "bigger surface ⇒ not cheaper" while free boosting does; exact Shapley matches
  the GAM's own contributions; a simplest-within-tolerance rule picks the GAM.
* **Q5** — cheap filters → mutual information → permutation importance; one-of-each correlated
  pair survives; selection *inside* CV is honest, outside it scores ~0.8 on pure noise.

Data is synthetic (`mlinterview/data.py`); nothing here is real client or market data.

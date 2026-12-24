# driftguard

**Detect, diagnose and handle data drift in machine learning systems.**

A model is trained on a snapshot of the world, and the world keeps moving.
`driftguard` compares production data against your training data. It tells you
*what* changed and *how much*, and whether it is a data-quality bug or real
drift. It then helps you respond: reweight old data, retrain on fresh data, or
let a model retrain itself when its error drifts.

```
reference data ──┐                                ┌─► HTML / JSON report
                 ├─► DriftDetector ─► DriftReport ─┼─► recommend_actions()
current batch ───┘   (per-feature + multivariate) └─► CI exit code

labelled stream ───► AdaptiveModel ─► DDM / ADWIN on errors ─► retrain on post-drift data
```

---

## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [What is data drift?](#what-is-data-drift)
4. [How driftguard detects drift](#how-driftguard-detects-drift)
5. [How to handle drift](#how-to-handle-drift)
6. [Command line](#command-line)
7. [API overview](#api-overview)
8. [Examples](#examples)
9. [Development](#development)

---

## Install

```bash
git clone https://github.com/thanhauco/data-drift-detection-ml
cd data-drift-detection-ml
pip install -e ".[dev]"
```

Requires Python 3.10+, numpy, scipy, pandas and scikit-learn.

## Quick start

```python
import pandas as pd
from driftguard import DriftDetector
from driftguard.handling import recommend_actions
from driftguard.report import save_html

reference = pd.read_csv("train.csv")        # what the model learned from
current = pd.read_csv("last_week.csv")      # what it sees now

detector = DriftDetector(reference, exclude=["customer_id", "label"], multivariate=["mmd", "classifier"])
report = detector.detect(current)

print(report.summary())
for rec in recommend_actions(report):
    print(rec)
save_html(report, "reports/drift.html")
```

```
Dataset drift: YES (2/6 features drifted, share=33%)
Reference rows: 5000  Current rows: 5000
  - age [numeric] severity=high psi=0.952 adj_p=0.00e+00
  - plan [categorical] severity=high psi=0.462 adj_p=4.52e-236
Multivariate mmd: statistic=0.0684 drift=YES
(high) retrain [age, plan]: A large share of the inputs shifted; retrain on recent labelled data, ...
(medium) reweight: If fresh labels are delayed, fit ImportanceWeighter(reference, current) ...
```

The HTML report is a single self-contained file. It includes reference vs current
histograms for every feature, recommendations and the multivariate results, and
it follows the system light/dark theme.

---

## What is data drift?

A supervised model learns the joint distribution `P(X, y) = P(y | X) · P(X)`.
Drift is any change to that joint distribution between training and serving.
Which part changed decides what you should do about it.

| Type | What changes | Example | Visible without labels? | Typical fix |
|---|---|---|---|---|
| **Covariate shift** | `P(X)`; `P(y \| X)` stable | App launches in a new country; users skew older | ✅ yes | Importance reweighting, retrain |
| **Prior / label shift** | `P(y)`; `P(X \| y)` stable | Fraud rate doubles during holidays | ⚠️ partly, via `P(X)` side-effects and prediction drift | Correct probabilities with `LabelShiftEstimator` |
| **Concept drift** | `P(y \| X)` | Competitor price cut: the same customer now churns | ❌ needs labels | Retrain on post-drift data |
| **Interaction drift** | Joint `P(X)` while every marginal is stable | Correlation between tenure and spend flips | ✅ only with multivariate tests | Investigate segments, retrain |
| **Data-quality "drift"** | The pipeline, not the world | Upstream join breaks → 10% nulls; new unmapped category | ✅ yes | Fix the pipeline, not the model |

Concept drift also has a *shape over time*:

```
abrupt        ────────┐________      sudden switch (policy change, outage)
gradual       ────╥─╥╥╥╥_╥__╥____     old and new concepts interleave
incremental   ────────╲________     the boundary slides continuously
recurring     ───┐__┌──┐__┌───      seasonality, weekday vs weekend
```

**Drift ≠ degradation.** A feature can shift a lot and barely matter to the
model, or shift slightly and break it. Data-drift checks are an early warning
when labels are slow. Labelled-error monitoring is the ground truth.

---

## How driftguard detects drift

### 1. Per-feature tests (`driftguard.stats`)

| Test | Feature kind | Measures | Notes |
|---|---|---|---|
| `ks_test` | numeric | Max CDF gap, p-value | Primary significance test for numeric features |
| `cramer_von_mises_test` | numeric | Integrated squared CDF gap | More sensitive to tails and spread |
| `wasserstein_test` | numeric | Earth mover's distance ÷ reference std | Scale-free: "how many σ the mass moved" |
| `chi2_test` | categorical | Frequency homogeneity, p-value | Primary test for categoricals; lists unseen categories |
| `psi` | both | Population Stability Index | Effect size. < 0.1 stable · 0.1–0.2 slight · 0.2–0.3 moderate · > 0.3 major |
| `js_divergence` | both | Jensen–Shannon distance ∈ [0, 1] | Symmetric and bounded |

Numeric features are binned on **reference quantiles**, so every bin holds an
equal share of training data. Categorical bins are the **union** of categories,
so unseen values show up instead of being silently dropped.

### 2. Significance *and* effect size

With 200,000 production rows, KS will call a 0.3-year shift in mean age
"significant" (p ≈ 1e-10), and nobody cares. With 50 rows, a real shift may
not reach significance. driftguard flags a feature only when **both**
conditions hold:

```
adjusted p-value < alpha   AND   PSI >= min_psi   (default 0.1)
```

A fixed PSI cutoff is too strict for small batches and high-cardinality
features: a 60-value category in a 200-row batch has a PSI near 0.6 with no
drift at all. `detector.calibrate(sample_size=200)` learns each feature's
threshold from the reference's own sampling noise. In that setup it cut the
false-alarm rate from 4% to 1%.

### 3. Multiple-testing correction

Testing 50 features at α = 0.05 gives ~2.5 false alarms per run by chance.
p-values are adjusted with **Benjamini–Hochberg** (false discovery rate,
default) or **Bonferroni** (family-wise error, conservative) before the
decision.

### 4. Multivariate tests

Per-feature tests can't see interaction drift. Two joint-distribution tests
cover it:

* **MMD** (`mmd_test`) is a kernel two-sample test with an RBF kernel, a median-heuristic
  bandwidth and a permutation p-value. In the test suite it catches a
  correlation flip from +0.9 to −0.9 where both marginal KS tests pass.
* **Domain classifier** (`classifier_drift_test`, a.k.a. adversarial validation)
  trains a random forest to tell reference rows from current rows. An out-of-fold ROC AUC
  of ≈ 0.5 means no drift, and higher means more separable. Its feature importances
  rank *which* features give the shift away.

### 5. Dataset verdict

The dataset is flagged when at least `drift_share` (default 30%) of features
drift, or when any multivariate test fires.

### 6. Streaming detectors (`driftguard.streaming`, `driftguard.concept`)

For signals that arrive one value at a time (a feature, a score, a per-row loss):

| Detector | Input | Idea | Good for |
|---|---|---|---|
| `PageHinkley` | any real value | Cumulative deviation from the running mean | Sustained mean shifts, direction-aware |
| `ADWIN` | any real value | Adaptive window; drops the stale prefix when sub-window means differ beyond a Hoeffding-style bound | General-purpose; its window length shows how long data has been stable |
| `DDM` | 0/1 errors | Error rate `p + s` vs its historical minimum; **warning** at 2σ, **drift** at 3σ | Classifier concept drift |
| `EDDM` | 0/1 errors | Distance *between* errors | Earlier detection of gradual drift (more false alarms) |

### 7. Monitoring over time (`driftguard.monitor`)

`DriftMonitor` splits timestamped data into windows, tracks PSI per feature
per window, finds when drift began, and alerts only after it has persisted:

```python
from driftguard import DriftMonitor

monitor = DriftMonitor(reference, time_column="ts", freq="W", persistence=2,
                       on_alert=lambda a: print(a.message))
result = monitor.run(production)
result.first_drift(); result.history(); result.psi_table()
```

---

## How to handle drift

Work through these steps in order. `recommend_actions(report)` encodes this playbook.

### Step 1: Rule out data-quality bugs

Most "drift" alerts in production are pipeline problems. driftguard reports a
missing-rate jump per feature and the share of rows in unseen categories, and
ranks `check_data_pipeline` / `update_encoders` above everything else. Fixing
a broken join beats retraining on broken data.

### Step 2: Decide whether it matters

Check whether the drifted features are important to the model, and whether
labelled performance actually dropped. If drift is mild and performance is
stable, keep monitoring (`no_action` / `monitor_performance`).

Two tools help before labels arrive:

```python
from driftguard.impact import drift_impact, model_importances
from driftguard.performance import PerformanceEstimator

# Rank drift by PSI x model importance: big shifts in unused features sink to the bottom
drift_impact(report, model_importances(model, X_val, y_val))

# Expected accuracy / precision / recall / F1 of an unlabelled batch (binary classifiers)
PerformanceEstimator(model).fit(X_val, y_val).estimate(X_new)
```

The estimate assumes `P(y | X)` is unchanged and gets less precise as inputs move
further from the reference (within ~2.5 points at a 0.5σ shift in the tests,
~5 at 1σ). It **cannot see concept drift**: only real labels can.

### Step 3: Labels delayed? Reweight for covariate shift

If only `P(X)` moved, old labels are still correct, just weighted wrongly.
`ImportanceWeighter` estimates `w(x) = p_current(x) / p_reference(x)` from
out-of-fold domain-classifier probabilities. Pass the weights as
`sample_weight`:

```python
from driftguard.handling import ImportanceWeighter

weighter = ImportanceWeighter().fit(reference[features], current[features])
print(weighter.domain_auc_, weighter.overlap)   # how different, and how much usable overlap
model.fit(reference[features], reference["label"], sample_weight=weighter.weights_)
```

On the bundled covariate-shift scenario (`examples/02_handle_covariate_shift.py`):

| Model trained on reference data | Log-loss on current | AUC on current | Predicted vs actual churn |
|---|---|---|---|
| unweighted | 0.641 | 0.703 | 44.0% vs 52.3% |
| **importance-weighted** | **0.558** | **0.788** | **52.6% vs 52.3%** |

Reweighting helps when the model is *misspecified*. It shifts capacity toward
the region that now matters. Watch `overlap` (effective sample size ÷ n): when it
gets very small, the domains barely overlap and you need new labels.

If instead the *class balance* moved (label shift), `LabelShiftEstimator`
recovers the new class frequencies from unlabelled predictions and corrects the
probabilities, with no retraining. In example 04 the positive rate falls from 48% to 15%;
it estimates 15.2%, and accuracy goes from 0.772 to 0.876.

```python
from driftguard.handling import LabelShiftEstimator

shift = LabelShiftEstimator(model).fit(X_val, y_val)   # labelled held-out data
shift.estimate(X_new)                                  # no labels needed
proba = shift.predict_proba(X_new)
```

### Step 4: Labels available? Retrain on post-drift data

For concept drift there is no way around new labels. `AdaptiveModel` automates
the loop. It predicts each labelled batch before learning from it, feeds per-row
errors to a detector (`DDM` by default; `ADWIN` or `PageHinkley` for regression
losses), and on drift collects data **from the first warning** until it has
`min_retrain_size` post-drift rows. It then retrains on exactly that data, so
old-concept rows don't contaminate the new model.

```python
from driftguard.handling import AdaptiveModel

model = AdaptiveModel(LogisticRegression(), min_retrain_size=300).fit(X_train, y_train)
for X_batch, y_batch in labelled_batches:
    preds = model.predict(X_batch)          # serve
    events = model.update(X_batch, y_batch) # learn when labels land
```

`examples/03_concept_drift_stream.py`, mean accuracy after the drift point:

| Drift shape | Static model | AdaptiveModel |
|---|---|---|
| abrupt | 0.50 | **0.91** |
| gradual | 0.56 | **0.87** |
| incremental | 0.57 | **0.84** |

### Step 5: Prevent the next incident

* Run `driftguard compare ... --fail-on-drift` on a schedule or in CI, before
  promoting a new training set or after each data load.
* Version the reference set together with the model it trained.
* Keep encoders tolerant (`handle_unknown="ignore"`) so unseen categories degrade
  gracefully instead of crashing.

---

## Command line

```bash
# Batch comparison: summary + recommendations, optional JSON/HTML, CI-friendly exit code
driftguard compare train.csv prod_week42.parquet \
    --exclude customer_id label \
    --multivariate mmd classifier \
    --html reports/week42.html --json reports/week42.json \
    --fail-on-drift

# Drift per week, alerting after 2 consecutive drifting windows
driftguard monitor events.csv --reference train.csv --time-column ts --freq W --persistence 2

# Online detection over a single column (feature, score or 0/1 error)
driftguard stream predictions.csv --column is_error --detector ddm
```

`compare` options: `--features`, `--exclude`, `--categorical`, `--numeric`,
`--alpha`, `--correction {bh,bonferroni,none}`, `--min-psi`, `--drift-share`,
`--calibrate`, `--bins`, `--title`. Supported inputs are CSV, Parquet, JSON and JSONL.
`python -m driftguard` works too.

---

## API overview

| Module | Key objects |
|---|---|
| `driftguard` | `DriftDetector`, `DriftMonitor`, `DriftReport`, `FeatureDrift`, `ADWIN`, `PageHinkley`, `DDM`, `EDDM` |
| `driftguard.stats` | `ks_test`, `cramer_von_mises_test`, `wasserstein_test`, `psi`, `js_divergence`, `chi2_test`, `mmd_test`, `classifier_drift_test` |
| `driftguard.stats.correction` | `benjamini_hochberg`, `bonferroni` |
| `driftguard.performance` | `PerformanceEstimator`, `expected_metrics`, `realized_metrics` |
| `driftguard.impact` | `drift_impact`, `model_importances` |
| `driftguard.handling` | `ImportanceWeighter`, `LabelShiftEstimator`, `AdaptiveModel`, `recommend_actions` |
| `driftguard.report` | `render_html`, `save_html` |
| `driftguard.simulate` | `make_scenario`, `make_stream` |

`DriftReport` gives you `.summary()`, `.to_frame()`, `.to_dict()`, `.to_json()`,
`.drifted_features` (most severe first), and per-feature evidence under
`.features[name]` (`tests`, `psi`, `adjusted_p_value`, `stats`).

---

## Examples

```bash
python examples/01_batch_drift_report.py      # every drift type, HTML reports in ./reports
python examples/02_handle_covariate_shift.py  # importance reweighting before labels arrive
python examples/03_concept_drift_stream.py    # AdaptiveModel vs static on abrupt/gradual/incremental drift
python examples/04_monitor_and_label_free.py  # weekly monitoring, impact, label-free accuracy, label shift
```

Example 01 also shows each detector's blind spots:

| Scenario | Per-feature tests | MMD | Label check |
|---|---|---|---|
| none | – | – | – |
| covariate | `age`, `plan` | ✅ | – |
| prior | – | ✅ (`P(X)` side-effect) | ✅ 45% → 70% |
| concept | – | – | – → needs labelled-error monitoring |
| interaction | – | ✅ | – |

## Development

```bash
pip install -e ".[dev]"
pytest
```

```
driftguard/
├── stats/            univariate, divergence, multivariate (MMD), classifier, correction
├── detector.py       DriftDetector, DriftReport
├── streaming.py      PageHinkley, ADWIN
├── concept.py        DDM, EDDM
├── monitor.py        DriftMonitor over time windows
├── performance.py    label-free performance estimation
├── impact.py         drift x model importance
├── handling/         ImportanceWeighter, LabelShiftEstimator, AdaptiveModel, recommend_actions
├── report.py         HTML report
├── simulate.py       synthetic drift scenarios and streams
└── cli.py            `driftguard` command
```

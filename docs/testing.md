# Testing and accuracy

`make test` runs every suite in `backend/tests/`. Each test writes its cache to a temporary folder.

## What the suites cover

| File | Checks |
|---|---|
| `test_scores.py` | Every model against plain scikit-learn, through the HTTP API, plus the cache |
| `test_parity.py` | 20 different graph shapes against hand-written scikit-learn code, plus the red wine file |
| `test_engine.py` | Whole graphs: classification, regression, refused mismatches, dataset changes, PCA, the training log |
| `test_models.py` | Preprocessing, each model's limits, prediction from a typed row |
| `test_compat.py` | Which tasks each kind of target allows, and the reasons shown |
| `test_api.py` | Health, catalog, the `data/` folder, uploads |
| `test_ingest.py` | CSV, JSON, Excel, SQLite, SQL scripts, and refused SQL |

## Same results as plain scikit-learn

`test_scores.py` runs all 7 supervised models on 5 real tables (iris, wine, breast cancer, red wine quality, greenhouse species) and 2 regression targets (diabetes, greenhouse price): 49 combinations. For each, the reference side reads the table straight from its source, without mlblox's loaders, and fits scikit-learn by hand with each block's defaults. The test requires:

- the same features used by the model,
- the same train scores and test scores, to four decimals,
- the same answer for a typed row through `POST /api/predict`.

Four more cases put Normalise before the split, on a numeric class target (red wine quality) and on a regression target (diabetes).

`test_parity.py` varies the graph instead: Select features, Normalise, or PCA before the split; K-means; and non-default parameters for every model. XGBoost's text labels are encoded the same way on both sides; K-means is compared by inertia, because cluster numbers can come out in a different order.

To be sure the comparisons can fail, the reference was once changed to 5 → 6 neighbours: all seven K nearest cases failed.

## Cache checks

- The same graph run twice gives identical scores under two different run ids.
- An older run keeps its own model: after a 1-neighbour run and then a 40-neighbour run, the first still predicts like 1 neighbour.
- After `MLBLOX_RUNS_KEPT` newer runs, the old run says it expired (HTTP 400), rather than failing.
- Two models fed by one split score exactly as each does alone.
- Changing a sample table in memory does not change the next load.

## Against published results

Run with the same split as the published code, mlblox gives the same numbers:

| Setup | Published | mlblox |
|---|---|---|
| Diabetes, linear regression, 20% test, seed 42 | test R² 0.453, train 0.528 | test 0.4526, train 0.5279 |
| Wine, logistic and K nearest, 20% stratified test, seed 42 | 97.22% each, random forest 100% | 97.22% each, random forest 100% |
| Red wine quality, random forest | about 68–70% | 64–70% over five seeds |

Breast cancer logistic regression with a 20% stratified test at seed 42 is published at 98.25%; mlblox gives 96.49%. The model is the same: the published code labels the classes 0 and 1, mlblox keeps the names "malignant" and "benign", and a stratified split picks different test rows for different labels. Plain scikit-learn with the text labels also gives 96.49%.

Small tables move a lot with the seed: diabetes linear regression scores test R² from 0.36 to 0.59 over seeds 0–9. Compare models over a few seeds, not one.

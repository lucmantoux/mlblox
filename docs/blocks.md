# Blocks

Every block, its ports, and every parameter with its default. Ports carry either a **table** or a **model**. Each block's Theory tab in the app has the equations.

## Data

### Data — load a table

Outputs: `data` (table).

| Parameter | Default | Meaning |
|---|---|---|
| Source | Sample | **Sample**, **Imported** (a file in the `data/` folder), **Upload**, or **SQL** |
| Sample | Iris | Iris, Wine, Breast cancer, or Diabetes |
| Imported file | — | A file from `data/` |
| Sheet | first sheet | Excel sheet to read |
| Query | — | One `SELECT` on a SQLite database |

See [Data](data.md) for formats and target detection.

## Prepare

### Normalise — scale numeric features

Input and output: `data` (table).

| Parameter | Default | Meaning |
|---|---|---|
| Method | standard | **standard**: subtract the mean, divide by the standard deviation. **minmax**: map to 0–1. **robust**: subtract the median, divide by the interquartile range. |
| Features | all numeric | Leave empty to scale every numeric feature |

Empty cells are filled with the median before scaling. The output table is marked **normalised** and remembers the scale, so:

- A model trained on it does not scale again.
- Raw rows (a typed Predict row, or a raw test table) are scaled the same way before predicting.
- A numeric target is scaled too. Classifiers train on the original classes, and regression errors and predictions are reported in the original units.

A table can only be normalised once.

### PCA — fewer axes

Input and output: `data` (table).

| Parameter | Default | Meaning |
|---|---|---|
| Components | 2 (1–10) | How many new axes to keep |
| Keep the last feature | on | Leave the last column unchanged, so it can stay the target |

The numeric features (except the kept last column) are median-filled, standardised, and projected onto the principal components, named `PC1`, `PC2`, and so on. Text columns pass through. The output is raw, not normalised.

### Split train / test — hold out rows

Input: `data`. Outputs: `train` and `test` (tables).

| Parameter | Default | Meaning |
|---|---|---|
| Test share | 0.25 (0.05–0.5) | Fraction of rows held out |
| Shuffle | on | Mix the rows before cutting |
| Seed | 0 | Same seed, same split |
| Stratify | — | A class feature, so both sides keep the same class mix |

Stratify is skipped, with a note, when the feature is missing, is a measurement rather than classes, or has a class with fewer than 2 rows.

### Select features — keep or drop features

Input and output: `data` (table).

| Parameter | Default | Meaning |
|---|---|---|
| Mode | keep | Keep the checked features, or drop them |
| Features | — | Leave empty to keep every feature |

Names that are not in the table are left out with a note. A selection that would remove every feature is refused.

### Stack samples — more rows

Inputs: `top` and `bottom`. Output: `data`. Puts the bottom table's rows under the top's. Both must be raw, or both normalised by the same Normalise block.

## Models

Every model takes a table on `data` and outputs a `model`. K-means also outputs the table with a `cluster` column.

All supervised models share these parameters:

| Parameter | Default | Meaning |
|---|---|---|
| Target | guessed | The column to predict. Empty means mlblox guesses (see [Data](data.md)). |
| Task | auto | **auto**, **classification**, or **regression**. A task that does not fit the target is refused with the reason. |
| Scale numbers | on for Linear, K nearest, SVM, Neural net; off for trees | Standardise numeric features inside the model. Ignored after Normalise. |
| Drop identifiers | on | Leave out columns that look like ids |
| Seed | 0 | Same seed, same random choices |

Before fitting, every model also leaves out free-text columns, columns that never change, and columns that copy the target or identify it exactly; each one is named in the notes. Empty numeric cells get the median, empty category cells the most common value. Categories with up to 30 values are one-hot encoded; with more, they become ranks.

| Block | Classification | Regression | Its own parameters (defaults) |
|---|---|---|---|
| **Linear** | logistic regression | least-squares line | Fit intercept (on), Inverse penalty C (1, classification only) |
| **K nearest** | neighbour vote | neighbour average | Neighbors (5), Weights (uniform or distance) |
| **Decision tree** | classification tree | regression tree | Max depth (4; 0 = unlimited), Min rows per leaf (1) |
| **Random forest** | forest classifier | forest regressor | Trees (100), Max depth (0 = unlimited), Min rows per leaf (1) |
| **XGBoost** | gradient-boosted classifier | gradient-boosted regressor | Trees (80), Max depth (3), Learning rate (0.1) |
| **SVM** | support vector classifier | support vector regressor | Kernel (rbf, linear, poly), Penalty C (1), Gamma (scale or auto; not used by linear) |
| **Neural net** | multilayer perceptron | multilayer perceptron | Hidden layers ("32,16"), Activation (relu, tanh, logistic), Learning rate (0.001), Iterations (200) |

Limits: SVM refuses more than 5,000 training rows or more than 8 classes. Classification refuses more than 30 classes. Neighbors is lowered to the number of training rows if it is larger.

### K-means — group the rows

| Parameter | Default | Meaning |
|---|---|---|
| Clusters | 3 (2–12) | How many groups to look for |
| Ignore class feature | on | Leave out a column that is only class labels, so it cannot define the groups |
| Scale numbers | on | Standardise before measuring distance |
| Seed | 0 | Same seed, same groups |

K-means runs 10 restarts and keeps the best. It reports silhouette (1 means cleanly separated groups) and inertia (total squared distance to the centres).

## Check

### Metrics — score the model

Inputs: `model` and `data`. Connect the **test** rows to `data`. Shows the train and test scores side by side, a confusion matrix for up to 12 classes, and notes such as a class that dominates the rows or a test table the same size as the training table.

### Predict — type one row

Input: `model`. Lists the features the model trained on with an example value, and returns a prediction (and class probabilities for classifiers) for the row you type.

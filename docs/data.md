# Data

## Sources

A Data block reads from one of four sources.

| Source | What it reads |
|---|---|
| **Sample** | A built-in teaching table: no upload needed |
| **Imported** | A file you put in the `data/` folder at the repository root. **Refresh data folder** picks up new files. |
| **Upload** | A file from your computer. You can also drop it onto the plane. |
| **SQL** | One `SELECT` statement on an uploaded or imported SQLite database |

### Formats

CSV, TSV, and TXT (the separator is detected: comma, semicolon, tab, or pipe), JSON and JSON lines, Excel (`.xlsx`, `.xls`, with a sheet picker), SQLite (`.sqlite`, `.db`, `.sqlite3`; the first table loads by default), and SQL scripts (`.sql`, run into a temporary database).

On load, mlblox trims column names, renames duplicates, reads numbers stored as text as numbers, reads dates as dates, and drops columns that are completely empty. If the first row looks like data rather than names, columns are named `feature_1`, `feature_2`, and so on. Each change is reported in the block's notes.

Limits: uploads up to 50 MB, and the first 100,000 rows of any table. Both are set in `.env` ([Configuration](configuration.md)).

SQL queries are read-only: only one `SELECT` runs, and attaching other databases or changing settings is refused.

## Included tables

| Table | Rows | Target | Task | Origin |
|---|---|---|---|---|
| Iris (sample) | 150 | `species` | classification, 3 classes | Fisher, via scikit-learn |
| Wine (sample) | 178 | `cultivar` | classification, 3 classes | UCI, via scikit-learn |
| Breast cancer (sample) | 569 | `diagnosis` | classification, benign or malignant | UCI Wisconsin diagnostic, via scikit-learn |
| Diabetes (sample) | 442 | `progression` | regression | Efron et al., via scikit-learn |
| `data/winequality-red.csv` | 1,599 | `quality` | classification, 6 scores | UCI Wine Quality (Cortez et al., 2009) |
| `data/flowers.csv` | 24 | `species` | classification | small made-up flower table |
| `data/greenhouse.sqlite` | 2,400 | `species` or `price` | classification or regression | made-up and noisier, table `plants` |

The greenhouse table is synthetic: its species barely overlap and its price is built from the other columns, so near-perfect scores on it are expected. Use red wine quality and diabetes to see how models do on hard, real data.

## How the target is chosen

When a model's **Target** is empty, mlblox suggests one: the first column with a usual target name (`target`, `label`, `class`, `species`, `diagnosis`, `outcome`, `progression`, `price`, `category`, and a few others), otherwise the last column that is not an id or free text.

When the Data block switches to a new table, models are pointed at the **last column** of that table. If a model names a target that is not in its table, it uses the last column and says so.

## How the task is decided

With Task set to auto, mlblox looks at the target before training and refuses a task that does not fit:

- Text labels or true or false values are **classes**: classification only.
- A number with many different values is a **measurement**: regression only.
- Whole numbers with few values (up to 8) are treated as classes, unless the column name sounds like a quantity (`price`, `age`, `score`, `count`, `length`, and so on); then both tasks are allowed and regression is the default.
- Years, ids, empty columns, and columns that never change get their own message.

The reason is shown on the Data block and in the model's notes, for example "quality has 6 whole-number values (5, 6, 7). They behave as class labels, not as a measurement."

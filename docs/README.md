# mlblox documentation

mlblox is a no-code canvas for classical machine learning. You drag blocks onto a dotted plane, wire them together, and press Run. The browser draws the graph; a Python API loads the data, fits scikit-learn and XGBoost models, and scores them.

| Page | Read it when you want to |
|---|---|
| [User guide](user-guide.md) | Build, run, save, and read a graph on the canvas |
| [Blocks](blocks.md) | Know what every block does, its ports, and every parameter with its default |
| [Data](data.md) | Load a sample, a file, a database, or a SQL query, and know how the target is chosen |
| [Architecture](architecture.md) | Understand the code layout, how a run flows, the cache, and the HTTP API |
| [Configuration](configuration.md) | Change ports, limits, and folders through `.env` |
| [Testing and accuracy](testing.md) | See how the results are checked against plain scikit-learn and published numbers |

## Quick start

From the repository root:

1. `make install` installs Python and canvas dependencies, and creates `.env`.
2. `make dev` starts the API and the canvas.
3. Open the canvas at <http://127.0.0.1:5173>, press **Iris example**, then **Run**.

`make test` runs the test suite.

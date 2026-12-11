# mlblox

mlblox is a no-code canvas for classical machine learning. Blocks sit on a dotted plane and wire together. Each model checks the target before it fits, so a regression is refused on class labels and a classifier is refused on a measurement.

The canvas runs in the browser. Loading data and fitting models run in Python.

Files in `data/` — CSV, JSON, Excel, or SQLite — appear on a Data block when the source is Imported. `data/flowers.csv` is a small flower table. `data/greenhouse.sqlite` is a larger, noisier version: a class, `species`, and a measurement, `price`. `data/winequality-red.csv` is the UCI red wine quality table: laboratory measurements of 1,599 wines, with the quality score in the last column.

The full documentation is in [`docs/`](docs/README.md): a user guide, every block and parameter, data sources, architecture and API, configuration, and how the results are tested.

Ports, the cache folder, upload and row limits, and other settings live in `.env`. `make install` creates it from `.env.example`, which explains each value.

From this folder:

- `make install` installs the Python and canvas dependencies.
- `make dev` starts the API and the canvas together.
- `make backend` starts the API on `API_PORT` (8787 by default).
- `make frontend` starts the canvas on `FRONTEND_PORT` (5173 by default).
- `make test` runs the tests.

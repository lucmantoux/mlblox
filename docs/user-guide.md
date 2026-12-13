# User guide

## The screen

- **Toolbar** (top): **Run**, **Iris example**, **Clear**, **Graphs** (save and load), and the light or dark theme.
- **Palette** (left): every block, grouped as Data, Prepare, Models, and Check.
- **Plane** (middle): the dotted canvas where blocks sit and cables connect them.
- **Inspector** (right): opens when you double-click a block's heading.

## Building a graph

1. **Add a block.** Drag it from the palette onto the plane. You can also drop a file from your computer straight onto the plane; it becomes a Data block with that file loaded.
2. **Connect blocks.** Drag from an output port (right side of a block) to an input port (left side of another). A cable only snaps when the two ports carry the same kind of thing: a table goes into a table input, a model into a model input.
3. **Move and resize.** Drag a block by its heading. Drag the corner handle to resize it.
4. **Delete.** Select a block or a cable and press Backspace or Delete.
5. **Move around.** Scroll with two fingers or the mouse wheel to pan, or drag an empty part of the plane. Hold Control or Command while scrolling, or pinch, to zoom. The **+** and **−** buttons zoom too.

A typical graph is:

```
Data → Split train / test → model → Metrics
                └──── test rows ────┘
```

The training rows go into the model. The model and the test rows both go into Metrics, so the test score is measured on rows the model never saw.

## The inspector

Double-click a block's heading to open it. The tabs are:

| Tab | Shows |
|---|---|
| **Parameters** | Every setting of the block. For the Predict block, this tab is the form where you type one row. |
| **Visualise** | A plot. Data blocks show the table; fitted models show their class regions or regression curve over two features you choose, with the training points. Features not on the axes take the values of the nearest training rows, so the colours match what the model does with real rows; a dark ring marks a training row the model gets wrong. |
| **Theory** | What the block does, when to use it, what to watch out for, and its equations. |
| **Output** | The block's notes from the last run, a preview of its table, and for Normalise the mean and spread of each feature. |

## Running

Press **Run**. Every block runs in order; each block's face then shows a short result, such as `150 rows · species · classification` or a score table. A block that fails turns red with the reason, and blocks after it are skipped with "An earlier block did not finish".

After a successful run, the banner says **Graph ran.** and shows the **training log**, one line per model in run order:

- Neural net: the number of epochs, then every epoch with its loss.
- Other models: one line, for example `K nearest · no training loop · 5 neighbors · uniform weights`.
- PCA: how much of the spread the components keep.

**Hide log** and **Show log** collapse and expand the log. Clicking the banner text dismisses it.

When you change a parameter after a run, the button reads **Run again** to show that the results are out of date.

## Reading the scores

Metrics shows a **Train** and a **Test** column.

- Classification: Accuracy, F1, Precision, and Recall. F1, Precision, and Recall are averaged over classes, weighted by how many rows each class has.
- Regression: R², MAE (mean absolute error), and RMSE (root mean squared error), in the target's original units.
- K-means: Silhouette and inertia.

The test column is the honest one. A training score far above the test score means the model memorised its rows. K nearest with distance weights always scores 100% on its own training rows, because each row is its own nearest neighbour at distance zero; Metrics says so in its notes.

## Predicting one row

Connect a model's output to a **Predict** block and run. Its Parameters tab lists every feature the model trained on, with an example value. Type raw values (not normalised ones) and the block returns the prediction, and for classifiers the probability of each class. If the model was trained after Normalise, your values are scaled the same way automatically.

## Changing the dataset

When a Data block switches to a different table, the blocks after it are reset so the graph keeps working:

- **Select features** clears its list, which means every feature is kept.
- **Models** take the last column of the new table as the target, and the task goes back to auto. Their other settings stay.
- **Split** clears its stratify feature if that feature is gone.
- The previous run's results are cleared.

Reloading the same table, for example when the Visualise tab refreshes it, does not reset anything.

## Saving graphs

The canvas is saved in the browser automatically, so a reload brings it back.

To keep several graphs, open **Graphs**, type a name, and press **Save**. **Load** replaces the canvas with that graph (press Run to retrain it), and **Delete** removes it. Up to 20 named graphs are kept; saving under an existing name replaces it. Saved graphs live in this browser only.

"""The block catalog: ports, parameters, and the theory text shown beside the hyperparameters."""

from mlblox.schemas import (
    BlockSpec,
    CatalogResponse,
    CategorySpec,
    ParamSpec,
    PortSpec,
    EquationModel,
    TheoryModel,
)

_TASK = (
    "Regression is refused on class labels, and classification is refused on a continuous measurement. "
    "Auto reads the feature and picks the legal task."
)


def _eq(caption: str, expression: str) -> EquationModel:
    return EquationModel(caption=caption, expression=expression)


def _theory(
    summary: str,
    idea: str,
    when: str,
    watch: list[str],
    equations: list[EquationModel] | None = None,
) -> TheoryModel:
    return TheoryModel(
        summary=summary,
        idea=idea,
        when_to_use=when,
        watch_outs=watch,
        equations=equations or [],
    )


def _port(name: str, label: str, direction: str, dtype: str, required: bool = True) -> PortSpec:
    return PortSpec(name=name, label=label, direction=direction, dtype=dtype, required=required)


def _select(key: str, label: str, default: str, options: list[str], help_text: str) -> ParamSpec:
    return ParamSpec(key=key, label=label, kind="select", default=default, options=options, help=help_text)


def _number(
    key: str, label: str, default: float, low: float, high: float, step: float, help_text: str, kind: str = "int"
) -> ParamSpec:
    return ParamSpec(
        key=key,
        label=label,
        kind=kind,
        default=default,
        minimum=low,
        maximum=high,
        step=step,
        help=help_text,
    )


def _flag(key: str, label: str, default: bool, help_text: str) -> ParamSpec:
    return ParamSpec(key=key, label=label, kind="bool", default=default, help=help_text)


def _column(key: str, label: str, help_text: str) -> ParamSpec:
    return ParamSpec(key=key, label=label, kind="column", default="", help=help_text)


def _columns(key: str, label: str, help_text: str) -> ParamSpec:
    return ParamSpec(key=key, label=label, kind="columns", default=[], help=help_text)


def _target() -> ParamSpec:
    return _column("target", "Target", "Leave empty and mlblox will guess. The guess is checked before training.")


def _task() -> ParamSpec:
    return _select(
        "task",
        "Task",
        "auto",
        ["auto", "classification", "regression"],
        "Auto is recommended. A task that does not fit the target is refused.",
    )


def _seed() -> ParamSpec:
    return _number("seed", "Seed", 0, 0, 9999, 1, "Same seed, same random choices.")


def _scale(default: bool) -> ParamSpec:
    return _flag(
        "scale_numeric",
        "Scale numbers",
        default,
        "Subtract the mean and divide by the spread. Important for distance and linear models.",
    )


def _drop_ids() -> ParamSpec:
    return _flag("drop_identifiers", "Drop identifiers", True, "Ignore features that look like ids.")


def _supervised(scale: bool, extra: list[ParamSpec]) -> list[ParamSpec]:
    return [_target(), _task(), *extra, _scale(scale), _drop_ids(), _seed()]


def catalog() -> CatalogResponse:
    return CatalogResponse(categories=CATEGORIES, blocks=BLOCKS)


CATEGORIES = [
    CategorySpec(id="data", label="Data"),
    CategorySpec(id="prepare", label="Prepare"),
    CategorySpec(id="model", label="Models"),
    CategorySpec(id="check", label="Check"),
]

BLOCKS = [
    BlockSpec(
        type="data_source",
        label="Data",
        category="data",
        blurb="Load a table",
        theory=_theory(
            "Brings a table into the graph and reads what the features are.",
            "mlblox sniffs the file, names the features, and guesses which feature is the target. Class labels and measurements are not treated as the same kind of problem.",
            "Start every graph here. Use a sample, a file from the data folder, or a CSV, JSON, Excel, or SQLite upload.",
            [
                "The guessed target is a guess. Check it before you trust a score.",
                "A feature with a different value on every row is treated as an id, not as a target.",
            ],
        ),
        params=[
            _select(
                "source",
                "Source",
                "builtin",
                ["builtin", "library", "file", "sql"],
                "A sample, a file from the data folder, an upload, or a SQL query.",
            ),
            _select(
                "builtin",
                "Sample",
                "iris",
                ["iris", "wine", "breast_cancer", "diabetes"],
                "Classic tables you can run without uploading anything.",
            ),
            ParamSpec(key="library_file", label="Imported file", kind="text", default="", help="A file from the data folder."),
            ParamSpec(key="dataset_id", label="File", kind="text", default="", help="Set when you upload a file."),
            ParamSpec(key="sheet", label="Sheet", kind="text", default="", help="Excel sheet to load."),
            ParamSpec(key="query", label="Query", kind="text", default="", help="A single SELECT for a SQLite database."),
        ],
        inputs=[],
        outputs=[_port("data", "Data", "out", "dataset")],
    ),
    BlockSpec(
        type="normalize",
        label="Normalise",
        category="prepare",
        blurb="Scale numeric features",
        theory=_theory(
            "Puts numeric features on a comparable scale and marks the table as normalised.",
            "Standard subtracts the mean and divides by the spread. Min-max squeezes values into 0–1. Robust uses the median and the interquartile range, so outliers pull less. One table goes in, and the same table comes out scaled. Every later block can see that the numbers are normalised.",
            "On the training rows, before k-nearest neighbors, SVM, linear models, neural nets, and k-means. A model trained here applies this same scale when it later sees raw rows.",
            [
                "Trees and boosting do not need this.",
                "Normalising before the split learns the scale from the test rows too. Normalise the training rows, then score the raw test rows.",
                "A numeric target is scaled too. Predictions are put back into the original units.",
            ],
        ),
        params=[
            _select("method", "Method", "standard", ["standard", "minmax", "robust"], "How the numbers are rescaled."),
            _columns("columns", "Features", "Leave empty to scale every numeric feature. Class labels are skipped."),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("data", "Data", "out", "dataset")],
    ),
    BlockSpec(
        type="pca",
        label="PCA",
        category="prepare",
        blurb="Fewer axes",
        theory=_theory(
            "Turns many numeric features into a few new axes that keep as much of the spread as possible.",
            "Each component is a weighted mix of the original features. The first one points along the widest spread. The numbers are standardised first, so a feature with a wide range does not own the first axis.",
            "When features move together and you want a smaller table before a model.",
            [
                "The new columns are mixes, not the original measurements.",
                "Leave the last feature unchanged. Mixing a target into the components leaks the answer.",
            ],
            [_eq("Component", r"z_j = \frac{x_j - \mu_j}{\sigma_j}, \quad PC = ZW")],
        ),
        params=[
            _number("components", "Components", 2, 1, 10, 1, "How many new axes to keep."),
            _flag("keep_last", "Keep the last feature", True, "Leave the last feature unchanged so a model can predict it."),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("data", "Data", "out", "dataset")],
    ),
    BlockSpec(
        type="split_rows",
        label="Split train / test",
        category="prepare",
        blurb="Hold out rows",
        theory=_theory(
            "Cuts the table by rows into a training set and a test set.",
            "The model learns on Train. Metrics on Test tell you whether it works on rows it did not see. This is a horizontal split: same features, fewer rows on each side.",
            "Before you trust a score.",
            [
                "Shuffle when the file is ordered.",
                "Stratify only on a class feature. A measurement with many different numbers cannot be stratified.",
            ],
        ),
        params=[
            _number("test_size", "Test share", 0.25, 0.05, 0.5, 0.05, "Fraction of rows held out.", kind="float"),
            _flag("shuffle", "Shuffle", True, "Mix the rows before cutting."),
            _seed(),
            _column("stratify", "Stratify", "Optional class feature so both sides keep the same mix."),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[
            _port("train", "Train", "out", "dataset"),
            _port("test", "Test", "out", "dataset"),
        ],
    ),
    BlockSpec(
        type="select_columns",
        label="Select features",
        category="prepare",
        blurb="Keep or drop features",
        theory=_theory(
            "Keeps or drops features. This is a vertical split: same rows, fewer features.",
            "A model should see the measurements you believe are inputs, not ids, leaked answers, or features you would not have at prediction time.",
            "When you want to choose features by hand.",
            ["If you drop the target from the only branch, the model has nothing to learn."],
        ),
        params=[
            _select("mode", "Mode", "keep", ["keep", "drop"], "Keep the checked features, or drop them."),
            _columns("columns", "Features", "Leave empty to keep every feature. A new dataset clears this list."),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("data", "Data", "out", "dataset")],
    ),
    BlockSpec(
        type="stack_rows",
        label="Stack samples",
        category="prepare",
        blurb="More rows",
        theory=_theory(
            "Stacks two tables row-wise so you have more samples.",
            "Features are matched by name. A feature present on only one side is left empty on the other. This is a horizontal merge.",
            "When two files hold the same measurements.",
            ["Different units under the same feature name are stacked as-is."],
        ),
        params=[],
        inputs=[
            _port("top", "Top", "in", "dataset"),
            _port("bottom", "Bottom", "in", "dataset"),
        ],
        outputs=[_port("data", "Data", "out", "dataset")],
    ),
    BlockSpec(
        type="linear",
        label="Linear",
        category="model",
        blurb="Line or logistic",
        theory=_theory(
            "A straight line for a measurement, or logistic regression for classes.",
            "Each feature gets a weight. Regression predicts the weighted sum. Classification turns that sum into a probability of each class. The block picks one of those and refuses the other.",
            "When you want a first baseline you can explain.",
            [_TASK, "A straight line cannot capture curves. Outliers pull it."],
            [
                _eq("Regression", r"\hat{y} = b + w_1 x_1 + w_2 x_2 + \cdots + w_p x_p"),
                _eq("Squared error", r"L = \sum_i (y_i - \hat{y}_i)^2"),
                _eq("Logistic, two classes", r"P(y = 1 \mid x) = \frac{1}{1 + \exp(-(b + w \cdot x))}"),
                _eq("Logistic, several classes", r"P(y = k \mid x) = \frac{\exp(w_k \cdot x)}{\sum_j \exp(w_j \cdot x)}"),
            ],
        ),
        params=_supervised(
            True,
            [
                _flag("fit_intercept", "Fit intercept", True, "Allow the line to sit above or below zero."),
                _number(
                    "C",
                    "Inverse penalty",
                    1,
                    0.01,
                    100,
                    0.01,
                    "Classification only. Higher trusts the data more.",
                    kind="float",
                ),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="knn",
        label="K nearest",
        category="model",
        blurb="Vote of the neighbors",
        theory=_theory(
            "Predicts from the closest examples already seen.",
            "To label a new row, find the k nearest training rows and let them vote, or average their numbers. Classification and regression are different votes, and the wrong one is refused.",
            "When the pattern is local and you do not have too many features.",
            [_TASK, "Unscaled features with a wide range dominate the distance. k = 1 memorizes."],
            [
                _eq("Distance", r"d(x, x_i) = \sqrt{\sum_j (x_j - x_{ij})^2}"),
                _eq("Classification", r"\hat{y} = \operatorname{mode}\{ y_i : i \in N_k \}"),
                _eq("Regression", r"\hat{y} = \frac{1}{k} \sum_{i \in N_k} y_i"),
                _eq("Distance weights", r"\hat{y} = \frac{\sum_{i \in N_k} y_i / d_i}{\sum_{i \in N_k} 1 / d_i}"),
            ],
        ),
        params=[
            _target(),
            _task(),
            _number("n_neighbors", "Neighbors", 5, 1, 40, 1, "How many nearby rows vote."),
            _select("weights", "Weights", "uniform", ["uniform", "distance"], "Distance gives closer rows a louder vote."),
            _scale(True),
            _drop_ids(),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="kmeans",
        label="K-means",
        category="model",
        blurb="Group the rows",
        theory=_theory(
            "Groups rows into k clusters without predicting a target.",
            "Place k centers, assign each row to the nearest center, move each center to the mean of its rows, and repeat. There is no accuracy. A class feature is left out so the groups come from the measurements.",
            "When you want to discover groups rather than predict a known label.",
            [
                "You choose k. The result depends on where the centers start.",
                "Clusters are round in the scaled space, not arbitrary shapes.",
            ],
            [
                _eq("Assign each row", r"c_i = \arg\min_k \|x_i - \mu_k\|^2"),
                _eq("Move each center", r"\mu_k = \frac{1}{|C_k|} \sum_{i \in C_k} x_i"),
                _eq("Inertia", r"J = \sum_i \|x_i - \mu_{c_i}\|^2"),
            ],
        ),
        params=[
            _number("n_clusters", "Clusters", 3, 2, 12, 1, "How many groups to look for."),
            _scale(True),
            _drop_ids(),
            _flag(
                "ignore_label",
                "Ignore class feature",
                True,
                "Leave out a feature that is only class labels, so it cannot define the groups.",
            ),
            _seed(),
        ],
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[
            _port("model", "Model", "out", "model"),
            _port("data", "Data", "out", "dataset"),
        ],
    ),
    BlockSpec(
        type="tree",
        label="Decision tree",
        category="model",
        blurb="Yes or no questions",
        theory=_theory(
            "Learns a sequence of yes or no questions.",
            "Each question splits the rows. A classification tree predicts the majority class in a leaf. A regression tree predicts the average number. The block will not grow the wrong tree for the target.",
            "When you want rules a person can follow.",
            [_TASK, "A deep tree memorizes the training rows. Keep it shallow on small tables."],
            [
                _eq("Gini, classification splits", r"G = 1 - \sum_k p_k^2"),
                _eq("Variance, regression splits", r"V = \frac{1}{n} \sum_i (y_i - \bar{y})^2"),
                _eq("Leaf, classification", r"\hat{y} = \arg\max_k p_k"),
                _eq("Leaf, regression", r"\hat{y} = \bar{y}"),
            ],
        ),
        params=_supervised(
            False,
            [
                _number("max_depth", "Max depth", 4, 0, 20, 1, "0 grows until the leaves are pure."),
                _number("min_samples_leaf", "Min rows per leaf", 1, 1, 50, 1, "Stop splitting when a leaf would be smaller than this."),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="random_forest",
        label="Random forest",
        category="model",
        blurb="A crowd of trees",
        theory=_theory(
            "Many trees vote together.",
            "Each tree sees a bootstrap sample of the rows and a random subset of the features. Averaging them is more stable than one tree. A forest of classifiers is not a forest of regressors.",
            "When you want a strong default model on a table.",
            [_TASK, "Harder to explain than a single tree."],
            [
                _eq("Classification", r"\hat{y} = \operatorname{majority}\{ f_1(x), \ldots, f_T(x) \}"),
                _eq("Regression", r"\hat{y} = \frac{1}{T} \sum_{t=1}^{T} f_t(x)"),
            ],
        ),
        params=_supervised(
            False,
            [
                _number("n_estimators", "Trees", 100, 10, 400, 1, "How many trees vote."),
                _number("max_depth", "Max depth", 0, 0, 20, 1, "0 lets each tree grow until the leaves are small."),
                _number("min_samples_leaf", "Min rows per leaf", 1, 1, 20, 1, "Stop splitting when a leaf would be smaller than this."),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="xgboost",
        label="XGBoost",
        category="model",
        blurb="Trees that correct each other",
        theory=_theory(
            "Builds trees one after another, each one correcting the previous mistakes.",
            "Boosting fits a new tree to the remaining error and takes a small step, controlled by the learning rate. Classification and regression use different losses, and the block will not mix them.",
            "When you want high accuracy on a structured table.",
            [_TASK, "A high learning rate and deep trees can memorize the training rows."],
            [
                _eq("Next prediction", r"\hat{y}^{(t)} = \hat{y}^{(t-1)} + \eta f_t(x)"),
                _eq("Squared-error gradient", r"g_i = \hat{y}_i - y_i"),
                _eq("Logistic gradient", r"g_i = \sigma(\hat{y}_i) - y_i"),
            ],
        ),
        params=_supervised(
            False,
            [
                _number("n_estimators", "Trees", 80, 10, 400, 1, "How many correcting trees to add."),
                _number("max_depth", "Max depth", 3, 1, 10, 1, "How deep each tree is allowed to grow."),
                _number("learning_rate", "Learning rate", 0.1, 0.01, 0.5, 0.01, "How large a step each tree takes.", kind="float"),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="svm",
        label="SVM",
        category="model",
        blurb="Widest margin",
        theory=_theory(
            "Finds the boundary with the widest margin, or a tube around a numeric target.",
            "Only the points closest to the boundary define it. A kernel lets the boundary bend. Classification and regression are different problems, and a mismatch is refused. Many classes are a poor fit.",
            "When the groups are separable and the table is not huge.",
            [_TASK, "Training time grows quickly with the number of rows. Scale the numbers first."],
            [
                _eq(
                    "Classification",
                    r"\min_{w,b,\xi}\ \frac{1}{2}\|w\|^2 + C \sum_i \xi_i \quad \text{subject to} \quad y_i(w \cdot \phi(x_i) + b) \ge 1 - \xi_i",
                ),
                _eq("RBF kernel", r"K(x, x') = \exp(-\gamma \|x - x'\|^2)"),
                _eq("Regression tube", r"|y_i - (w \cdot \phi(x_i) + b)| \le \varepsilon + \xi_i"),
            ],
        ),
        params=_supervised(
            True,
            [
                _select(
                    "kernel",
                    "Kernel",
                    "rbf",
                    ["rbf", "linear", "poly"],
                    "Linear is a straight cut. Polynomial and RBF can bend.",
                ),
                _number("C", "Penalty", 1, 0.01, 100, 0.01, "Higher allows a tighter fit and less margin.", kind="float"),
                _select("gamma", "Gamma", "scale", ["scale", "auto"], "How far one row reaches. Used by RBF and polynomial, not by linear."),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="neural_net",
        label="Neural net",
        category="model",
        blurb="Stacked layers",
        theory=_theory(
            "Stacks layers that mix every feature, then adjusts the weights to reduce the error.",
            "Each layer computes a weighted sum and a nonlinearity such as ReLU. A classifier net and a regressor net do not share a loss, so the block refuses a task the target cannot support.",
            "When you suspect interactions that a straight line will miss, and you have enough rows.",
            [_TASK, "It needs scaled numbers, and it may stop before it has fully converged."],
            [
                _eq("Layer", r"z^{(\ell)} = W^{(\ell)} h^{(\ell-1)} + b^{(\ell)}"),
                _eq("ReLU", r"h^{(\ell)} = \max(0, z^{(\ell)})"),
                _eq("Regression output", r"\hat{y} = z^{(L)}"),
                _eq("Classification output", r"P(y = k \mid x) = \frac{\exp(z_k)}{\sum_j \exp(z_j)}"),
            ],
        ),
        params=_supervised(
            True,
            [
                ParamSpec(
                    key="hidden_layers",
                    label="Hidden layers",
                    kind="text",
                    default="32,16",
                    help="Comma-separated widths, for example 32,16.",
                ),
                _select("activation", "Activation", "relu", ["relu", "tanh", "logistic"], "The nonlinearity between layers."),
                _number(
                    "learning_rate",
                    "Learning rate",
                    0.001,
                    0.0001,
                    0.1,
                    0.0001,
                    "How large each weight update is.",
                    kind="float",
                ),
                _number("max_iter", "Iterations", 200, 20, 500, 1, "Stop after this many passes if it has not converged."),
            ],
        ),
        inputs=[_port("data", "Data", "in", "dataset")],
        outputs=[_port("model", "Model", "out", "model")],
    ),
    BlockSpec(
        type="metrics",
        label="Metrics",
        category="check",
        blurb="Score the model",
        theory=_theory(
            "Shows the score on the rows the model trained on, and the score on the table you connect, usually the test split.",
            "Classification reports accuracy, F1, and a confusion matrix. Regression reports R² and average error. K-means reports how tight the clusters are. The metric always matches the task the model actually fit.",
            "After a model, on the test split.",
            ["A high score on the training rows only means the model remembered them."],
        ),
        params=[],
        inputs=[
            _port("model", "Model", "in", "model"),
            _port("data", "Data", "in", "dataset", required=False),
        ],
        outputs=[],
    ),
    BlockSpec(
        type="predict",
        label="Predict",
        category="check",
        blurb="Type one row",
        theory=_theory(
            "You type one row. The fields are the features this model was trained on.",
            "If Normalise sits upstream, the numbers you type are scaled the same way before the model sees them. A class comes back as a class. A number comes back in the original units.",
            "When you want to try a row that is not already in the table.",
            ["Run the graph first. The fields appear after the model has trained."],
        ),
        params=[],
        inputs=[_port("model", "Model", "in", "model")],
        outputs=[],
    ),
]

BY_TYPE = {block.type: block for block in BLOCKS}

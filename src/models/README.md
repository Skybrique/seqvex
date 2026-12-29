# Models

Choose a task, then follow the linked guide for inputs, method, examples and limits. Component availability alone does not establish model acceptance. The [mandatory training-to-inference contract](../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory) applies to every model.

| Task | Method or boundary | Public path and guide |
|---|---|---|
| Ordinary least squares | Batch fit and refit | [`seqvex::models::linear::ols`](linear/ols/README.md) |
| Recursive least squares | Ordered supervised updates | [`seqvex::models::linear::rls`](linear/rls/README.md) |
| SGD regression | Incremental gradient updates | [`seqvex::models::linear::sgd`](linear/sgd/README.md) |
| Decision Tree regression | Fit a tree from selected rows | [`seqvex::models::trees::decision_tree`](trees/decision_tree/README.md) |
| Extra Trees regression | Randomized regression trees | [`seqvex::models::trees::extra_trees`](trees/extra_trees/README.md) |
| Gradient Boosting regression | Stagewise additive trees | [`seqvex::models::trees::gradient_boosting`](trees/gradient_boosting/README.md) |
| Regression bagging | Homogeneous Decision Tree or OLS members | [`seqvex::models::ensemble::bagging`](ensemble/bagging/README.md) |
| KNN regression | Reference-set ingestion and query. Full lifecycle acceptance remains unestablished. | [`seqvex::models::neighbors::knn`](neighbors/knn/README.md) |
| GRU recurrence | Stateful execution with supplied parameters. Training is unavailable. | [`seqvex::models::recurrent::gru`](recurrent/README.md) |

## Namespace migration (#27)

The former `models::classic` and `models::online` namespaces were removed without compatibility aliases. The table maps their former imports to current public paths. Consult the affected guide for present behavior and compatibility.

The table covers former `models::classic` imports for OLS, Decision Tree and KNN, former `models::online` imports for RLS, and the removal of both namespaces.

| Old import / path | New import / path |
|---|---|
| `seqvex::models::classic::linear_regression::{LinearRegression, RegressionError}` | `seqvex::models::linear::ols::{LinearRegression, RegressionError}` |
| `seqvex::models::classic::{LinearRegression, RegressionError}` | `seqvex::models::linear::ols::{LinearRegression, RegressionError}` |
| `seqvex::models::classic::decision_tree::{DecisionTree, DecisionTreeError, DecisionTreeNode}` | `seqvex::models::trees::decision_tree::{DecisionTree, DecisionTreeError, DecisionTreeNode}` |
| `seqvex::models::classic::{DecisionTree, DecisionTreeError, DecisionTreeNode}` | `seqvex::models::trees::decision_tree::{DecisionTree, DecisionTreeError, DecisionTreeNode}` |
| `seqvex::models::classic::knn::{Knn, KnnError, Reference}` | `seqvex::models::neighbors::knn::{Knn, KnnError, Reference}` |
| `seqvex::models::classic::{Knn, KnnError, Reference}` | `seqvex::models::neighbors::knn::{Knn, KnnError, Reference}` |
| `seqvex::models::online::rls::{Rls, RlsState, RlsSample, RlsError, RlsBatchError, RlsStateAdmissionError}` | `seqvex::models::linear::rls::{Rls, RlsState, RlsSample, RlsError, RlsBatchError, RlsStateAdmissionError}` |
| `seqvex::models::online::{Rls, RlsState, RlsSample, RlsError, RlsBatchError, RlsStateAdmissionError}` | `seqvex::models::linear::rls::{Rls, RlsState, RlsSample, RlsError, RlsBatchError, RlsStateAdmissionError}` |
| `seqvex::models::classic` (module) | Removed; no replacement module |
| `seqvex::models::online` (module) | Removed; no replacement module |

For migration history see [#27](https://github.com/Skybrique/seqvex/issues/27) and the [original coefficient-based reference](https://github.com/Skybrique/seqvex/blob/a050a9359e054af17c99fc06e7d1bfb7dc0b6a01/src/models/classic/README.md). Check [Cargo targets](../../Cargo.toml) for current paths.

The former `models::online` namespace is removed. Whether adaptive or online parameter updates belong in a dedicated model family remains a deferred architecture decision; RLS and SGD remain in `models::linear`.

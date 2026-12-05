# Project 3 — Tree-Based Methods

Three datasets, three tree problems — a single classification tree
with cost-complexity pruning, bagging and random forests for
classification, and boosting with a tuned shrinkage and depth —
following ISLR (2nd ed.) Chapter 8.

## The code file

### `code/tree_bagging_random_forest_boosting.R`

One script in three numbered exercises:

1. **OJ — a classification tree, pruned.** Predicting orange juice
   brand (`Purchase`) on the `OJ` data. A stratified split
   (`caret::createDataPartition`, seed 1) gives 800 training and 270
   test rows. The unpruned tree has 8 terminal nodes and a training
   error of 17.13%. Ten-fold cross-validation (`cv.tree()` with
   `prune.misclass`) chooses the pruned size, and the script ends with
   a side-by-side table of unpruned vs pruned training and test
   errors.
2. **Credit — bagging and random forests.** Predicting card ownership
   (`Own`) on the `Credit` data. Each fit resets the seed so the
   settings are the only thing that changes between runs. Bagging is a
   random forest with all predictors tried at every split (500 trees);
   variable importance is read two ways — the importance plot and
   MeanDecreaseGini — before the forest's `mtry` is varied.
3. **Hitters — boosting, tuned.** Predicting baseball players'
   `Salary`. Two small helper functions wrap the `gbm()` fit and its
   test MSE, then three searches are compared: shrinkage λ on its own
   (depth 3), interaction depth on its own (λ = 0.1), and a joint grid
   over both — ties resolved toward the smaller λ, then the smaller
   depth. The final model is refit at the winning pair, checked
   against the grid's best MSE, and its variable influence is
   reported.

## Data

- `OJ`, `Credit` and `Hitters`, all bundled with the `ISLR2` package.
  Nothing to download; see `data/README.md`.

## Packages

`ISLR2`, `caret`, `tree`, `randomForest`, `gbm`.

## Notes on the file in this repo

The script is the author's original homework file (`HWK3.R`), renamed
to match this series' naming, with one presentation change: the
`install.packages()` call at the top is commented out (the packages
are listed above). No code was changed.

This project replaces an earlier draft that sat in this folder from
2026-11-05 — a Boston-only lab script written before the homework
itself was available. It was never pushed to GitHub, and the homework
file above supersedes it.

## Status

Complete.

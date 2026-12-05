# Run once if needed:
# install.packages(c("ISLR2", "caret", "tree", "randomForest", "gbm"))

library(ISLR2)
library(caret)
library(tree)
library(randomForest)
library(gbm)
options(digits = 5)
pct <- function(x) sprintf("%.2f%%", 100 * x)
error_rate <- function(actual, predicted) mean(actual != predicted)
mse <- function(actual, predicted) mean((actual - predicted)^2)
compare_error <- function(pruned, original) {
  if (pruned > original) "higher" else if (pruned < original) "lower" else "the same"
}

#1a
data("OJ", package = "ISLR2")
dim(OJ)
table(OJ$Purchase)

partition_fraction <- (800 - 1) / nrow(OJ)
stopifnot(sum(ceiling(table(OJ$Purchase) * partition_fraction)) == 800)
set.seed(1)
oj_index <- as.vector(createDataPartition(
  OJ$Purchase, p = partition_fraction, list = FALSE
))
oj_train <- OJ[oj_index, ]
oj_test <- OJ[-oj_index, ]
stopifnot(nrow(oj_train) == 800, nrow(oj_test) == 270)
data.frame(Set = c("Training", "Test"), Rows = c(nrow(oj_train), nrow(oj_test)))
table(oj_train$Purchase)

dim(oj_train)
dim(oj_test)

#1b
set.seed(2026)
oj_tree <- tree(Purchase ~ ., data = oj_train)
summary(oj_tree)
plot(oj_tree)
text(oj_tree, pretty = 0, cex = 0.75)
title("Unpruned classification tree")

oj_train_pred <- predict(oj_tree, newdata = oj_train, type = "class")
oj_train_error <- error_rate(oj_train$Purchase, oj_train_pred)
oj_leaves <- sum(oj_tree$frame$var == "<leaf>")
data.frame(Training_error = oj_train_error, Terminal_nodes = oj_leaves)
cat("Training error:", pct(oj_train_error), " Terminal nodes:", oj_leaves, "\n")
#So the training error was 0.17125 and the terminal nodes was 8

#1c
oj_test_pred <- predict(oj_tree, newdata = oj_test, type = "class")
table(Actual = oj_test$Purchase, Predicted = oj_test_pred)
oj_test_error <- error_rate(oj_test$Purchase, oj_test_pred)
oj_test_error
cat("Test error:", pct(oj_test_error), "\n")


#1d
set.seed(2026)
oj_cv <- cv.tree(oj_tree, FUN = prune.misclass, K= 10)

oj_cv_table <- data.frame(Size = oj_cv$size,
                          CV_error = oj_cv$dev / nrow(oj_train))
oj_cv_table <- oj_cv_table[order(oj_cv_table$Size), ]
minimum_cv <- min(oj_cv_table$CV_error)
threshold_cv <- 1.10 * minimum_cv
best_size <- min(oj_cv_table$Size[oj_cv_table$CV_error <= threshold_cv + 1e-12])
print(oj_cv_table)
plot(oj_cv_table$Size, oj_cv_table$CV_error, type = "b",
     xlab = "Tree size (terminal nodes)", ylab = "CV misclassification rate")
abline(h = threshold_cv, col = "red", lty = 2)
abline(v = best_size, col = "blue", lty = 3)
legend("topright", c("110% of minimum CV error", "Selected size"),
       col = c("red", "blue"), lty = c(2, 3), bty = "n", cex = .8)
cat("Minimum CV error:", pct(minimum_cv), " Threshold:", pct(threshold_cv), " Selected leaves:", best_size, "\n")

#1e
oj_pruned <- prune.misclass(oj_tree, best = best_size)
if (best_size > 1) {
  plot(oj_pruned)
  text(oj_pruned, pretty = 0, cex = 0.8)
  title(paste("Pruned tree:", best_size, "leaves"))
} else {
  plot.new()
  text(0.5, 0.5, paste("Root-only tree; predicted class:", oj_pruned$frame$yval[1]))
}
summary(oj_pruned)

#1f
pruned_train_error <- error_rate(oj_train$Purchase,
predict(oj_pruned, newdata = oj_train, type = "class"))
pruned_test_error <- error_rate(oj_test$Purchase,
                                predict(oj_pruned, newdata = oj_test, type = "class"))
tree_comparison <- data.frame(
  Model = c("Unpruned", "Pruned"),
  Train_error = c(oj_train_error, pruned_train_error),
  Test_error = c(oj_test_error, pruned_test_error))
print(tree_comparison)
cat("Pruned training error is", compare_error(pruned_train_error, oj_train_error), "than/equal to unpruned.\n")
cat("Pruned test error is", compare_error(pruned_test_error, oj_test_error), "than/equal to unpruned.\n")

#2a
data("Credit", package = "ISLR2")
Credit$Own <- factor(Credit$Own)
str(Credit)
table(Credit$Own)
stopifnot(is.factor(Credit$Own), !anyNA(Credit))
set.seed(123)
credit_index <- as.vector(createDataPartition(Credit$Own, p = 0.8, list = FALSE))
credit_train <- Credit[credit_index, ]
credit_test <- Credit[-credit_index, ]
p <- ncol(credit_train) - 1
data.frame(Training_rows = nrow(credit_train), Test_rows = nrow(credit_test), Predictors = p)

# Reset seed per fit, explicitly keeping all other settings unchanged.
fit_forest <- function(ntree, mtry) {
  set.seed(2026)
  randomForest(Own ~ ., data = credit_train, ntree = ntree,
               mtry = mtry, importance = TRUE)
}
oob_error <- function(model) tail(model$err.rate[, "OOB"], 1)
forest_test_error <- function(model) {
  error_rate(credit_test$Own, predict(model, newdata = credit_test))
}
purity_importance <- function(model) {
  scores <- importance(model, type = 2)[, "MeanDecreaseGini"]
  data.frame(Variable = names(sort(scores, decreasing = TRUE)),
             MeanDecreaseGini = sort(scores, decreasing = TRUE), row.names = NULL)
#2b
  # 2(b): Bagging with 500 trees
  set.seed(2026)
  bag500 <- randomForest::randomForest(
    Own ~ .,
    data = credit_train,
    ntree = 500,
    mtry = ncol(credit_train) - 1,
    importance = TRUE
  )
  # Plot variable importance based on node purity
  randomForest::varImpPlot(
    bag500,
    type = 2,
    main = "Bagging: node-purity importance"
  )
  # Print the three most important variables
  bag_importance <- randomForest::importance(bag500, type = 2)
  
  bag_importance <- bag_importance[
    order(bag_importance[, "MeanDecreaseGini"], decreasing = TRUE),
    , drop = FALSE
  ]
  
  print(head(bag_importance, 3))
  
  # Predict the test labels and print the confusion matrix
  bag_test_pred <- predict(bag500, newdata = credit_test)
  
  print(table(
    Actual = credit_test$Own,
    Predicted = bag_test_pred
  ))
  
  # Calculate test and OOB misclassification rates
  bag500_test <- mean(bag_test_pred != credit_test$Own)
  bag500_oob <- tail(bag500$err.rate[, "OOB"], 1)
  
  print(data.frame(
    Test_error = bag500_test,
    OOB_error = bag500_oob
  ))
#2c
  tree_counts <- c(50, 100, 200, 500)
  bag_models <- lapply(tree_counts, function(n) fit_forest(ntree = n, mtry = p))
  bag_tuning <- data.frame(Trees = tree_counts,
                           OOB_error = vapply(bag_models, oob_error, numeric(1)))
  print(bag_tuning)
  # Candidate counts are ascending: ties select fewer trees.
  bag_best_index <- which.min(bag_tuning$OOB_error)
  bag_best <- bag_models[[bag_best_index]]
  bag_best_n <- tree_counts[bag_best_index]
  bag_best_test <- forest_test_error(bag_best)
  data.frame(Selected_trees = bag_best_n, Test_error = bag_best_test)
  
#2d
  purity_importance <- function(model) {
  scores <- randomForest::importance(model, type = 2)[, "MeanDecreaseGini"]
  scores <- sort(scores, decreasing = TRUE)
  
  data.frame(
    Variable = names(scores),
    MeanDecreaseGini = unname(scores)
  )
}
  
  purity_importance <- function(model) {
  scores <- randomForest::importance(model, type = 2)[, "MeanDecreaseGini"]
  scores <- sort(scores, decreasing = TRUE)

  data.frame(
    Variable = names(scores),
    MeanDecreaseGini = unname(scores)
  )
}
  m_start <- round(sqrt(p))
  rf500 <- fit_forest(ntree = 500, mtry = m_start)
  rf_importance <- purity_importance(rf500)
  varImpPlot(rf500, type = 2, main = "Random forest: node-purity importance")
  head(rf_importance, 3)
  table(Actual = credit_test$Own, Predicted = predict(rf500, credit_test))
  rf500_test <- forest_test_error(rf500)
  data.frame(mtry = m_start, Test_error = rf500_test, OOB_error = oob_error(rf500))
  
  
#2e
  m_values <- 2:9
  rf_models <- lapply(m_values, function(m) fit_forest(ntree = 500, mtry = m))
  rf_tuning <- data.frame(mtry = m_values,
                          OOB_error = vapply(rf_models, oob_error, numeric(1)))
  print(rf_tuning)
  # Ties select the smaller mtry; no test results are consulted.
  rf_best_index <- which.min(rf_tuning$OOB_error)
  rf_best <- rf_models[[rf_best_index]]
  rf_best_m <- m_values[rf_best_index]
  rf_best_test <- forest_test_error(rf_best)
  data.frame(Selected_mtry = rf_best_m, Test_error = rf_best_test)
  

#2f
  majority_label <- names(which.max(table(credit_train$Own)))
  baseline_error <- mean(as.character(credit_test$Own) != majority_label)
  forest_comparison <- data.frame(
    Model = c("Bagging 500", "Bagging selected by OOB", "RF initial", "RF selected by OOB", "Training-majority baseline"),
    Test_error = c(bag500_test, bag_best_test, rf500_test, rf_best_test, baseline_error))
  print(forest_comparison)
  
  
#3a
  data("Hitters", package = "ISLR2")
  hitters <- na.omit(Hitters)
  stopifnot(all(hitters$Salary > 0))
  hitters$Salary <- log(hitters$Salary)
  dim(hitters)
  summary(hitters$Salary)

 #3b
  hit_train <- hitters[1:200, ]
  hit_test <- hitters[201:nrow(hitters), ]
  data.frame(Training_rows = nrow(hit_train), Test_rows = nrow(hit_test))
  
  
#I defined two helper functions to simplify model fitting and evaluation.
  fit_boost <- function(lambda, depth) {
    set.seed(2026)
    gbm(Salary ~ ., data = hit_train, distribution = "gaussian",
        n.trees = 1000, shrinkage = lambda, interaction.depth = depth,
        n.minobsinnode = 10, bag.fraction = 0.5, train.fraction = 1,
        cv.folds = 0, n.cores = 1, verbose = FALSE)
  }
  boost_test_mse <- function(model) {
    pred <- predict(model, newdata = hit_test, n.trees = 1000)
    mse(hit_test$Salary, pred)
  }
  
#3c
  lambdas <- seq(0.001, 0.251, by = 0.05)
  lambda_models <- lapply(lambdas, function(lam) fit_boost(lam, depth = 3))
  lambda_results <- data.frame(Lambda = lambdas,
                               Test_MSE = vapply(lambda_models, boost_test_mse, numeric(1)))
  print(lambda_results)
  lambda_best <- which.min(lambda_results$Test_MSE)
  plot(lambda_results$Lambda, lambda_results$Test_MSE, type = "b",
       xlab = "Shrinkage (lambda)", ylab = "Test MSE (log salary)",
       main = "1,000 trees; depth 3")
  print(lambda_results[lambda_best, ])

#3d
  depths <- c(2, 4, 6, 8)
  depth_models <- lapply(depths, function(d) fit_boost(lambda = 0.1, depth = d))
  depth_results <- data.frame(Depth = depths,
                              Test_MSE = vapply(depth_models, boost_test_mse, numeric(1)))
  print(depth_results)
  depth_best <- which.min(depth_results$Test_MSE)
  plot(depth_results$Depth, depth_results$Test_MSE, type = "b",
       xlab = "Tree depth", ylab = "Test MSE (log salary)",
       main = "1,000 trees; shrinkage 0.1")
  print(depth_results[depth_best, ])
  

#3e
  joint_results <- data.frame(Lambda = numeric(), Depth = integer(), Test_MSE = numeric())
  for (lam in lambdas) {
    for (d in depths) {
      candidate <- fit_boost(lambda = lam, depth = d)
      joint_results <- rbind(joint_results,
                             data.frame(Lambda = lam, Depth = d, Test_MSE = boost_test_mse(candidate)))
    }
  }
  print(joint_results)
  # Loop order resolves ties by smaller lambda, then smaller depth.
  best_joint <- joint_results[which.min(joint_results$Test_MSE), ]
  print(best_joint)
  set.seed(2026)
  final_boost <- fit_boost(best_joint$Lambda, best_joint$Depth)
  final_mse <- boost_test_mse(final_boost)
  stopifnot(isTRUE(all.equal(final_mse, best_joint$Test_MSE)))
  
  boost_comparison <- data.frame(
    Search = c("3(c): lambda only", "3(d): depth only", "3(e): joint grid"),
    Lambda = c(lambda_results$Lambda[lambda_best], 0.1, best_joint$Lambda),
    Depth = c(3, depth_results$Depth[depth_best], best_joint$Depth),
    Test_MSE = c(lambda_results$Test_MSE[lambda_best], depth_results$Test_MSE[depth_best], final_mse))
  print(boost_comparison)
  
  # summary.gbm returns relative influence and draws the importance plot.
  boost_importance <- summary(final_boost, n.trees = 1000, plotit = TRUE,
                              las = 2, cex.names = 0.7)
  head(boost_importance, 5)
  cat("Final test MSE:", final_mse, "\n")
  

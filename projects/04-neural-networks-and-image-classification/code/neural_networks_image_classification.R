# Homework 5 — Neural Networks and Image Classification (STAT 4230)
#
# Originally a single Quarto document, built and rendered inside Codex.
# The code below is reproduced verbatim from that rendered report and
# assembled here into one R script, in the original order; the only
# additions are this header and the part/section markers.

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------

# Install these packages once if needed:
# install.packages(c("ISLR2", "torch", "torchvision", "jpeg", "jsonlite",
#                    "knitr", "rmarkdown"))
# torch::install_torch()
library(torch)
library(torchvision)
torch_set_num_threads(1)

# ---------------------------------------------------------------------
# Part 1 — Predicting fuel economy (ISLR2::Auto)
# ---------------------------------------------------------------------

# 1(a) Data preparation

auto <- na.omit(ISLR2::Auto)
auto <- auto[, -ncol(auto)]
predictors <- setdiff(names(auto), "mpg")
set.seed(2024)
test_rows <- sample(seq_len(nrow(auto)), size = floor(0.25 * nrow(auto)))
development_rows <- setdiff(seq_len(nrow(auto)), test_rows)
val_rows <- sample(development_rows, size = floor(0.20 * length(development_rows)))
train_rows <- setdiff(development_rows, val_rows)
train_scaled <- scale(auto[train_rows, ])
center <- attr(train_scaled, "scaled:center")
spread <- attr(train_scaled, "scaled:scale")

make_tensors <- function(scaled) {
  list(
    x = torch_tensor(scaled[, predictors, drop = FALSE], dtype = torch_float()),
    y = torch_tensor(scaled[, "mpg", drop = FALSE], dtype = torch_float())
  )
}

train <- make_tensors(train_scaled)
val <- make_tensors(scale(auto[val_rows, ], center = center, scale = spread))
test <- make_tensors(scale(auto[test_rows, ], center = center, scale = spread))

stopifnot(
  length(unique(c(train_rows, val_rows, test_rows))) == nrow(auto),
  length(test_rows) == floor(0.25 * nrow(auto)),
  length(predictors) == 7L,
  all(is.finite(train_scaled))
)

split_summary <- data.frame(
  Split = c("Fitting", "Validation", "Test"),
  Cars = c(length(train_rows), length(val_rows), length(test_rows))
)
knitr::kable(split_summary, row.names = FALSE)

# 1(b) Base model

make_model <- function(units1, units2, drop1 = 0.25, drop2 = 0.25) {
  nn_sequential(
    nn_linear(length(predictors), units1),
    nn_relu(),
    nn_dropout(p = drop1),
    nn_linear(units1, units2),
    nn_relu(),
    nn_dropout(p = drop2),
    nn_linear(units2, 1)
  )
}

epochs <- 10L
batch_size <- 32L
mpg_variance <- unname(spread["mpg"]^2)
# Shuffle once per epoch and reuse the resulting batches across models.
set.seed(2024)
batch_sets <- replicate(epochs, {
  order <- sample.int(length(train_rows))
  batch_rows <- split(order, ceiling(seq_along(order) / batch_size))
  lapply(batch_rows, function(rows) {
    list(x = train$x[rows, ], y = train$y[rows, ])
  })
}, simplify = FALSE)

mse_mpg <- function(model, data) {
  model$eval()
  with_no_grad({
    nnf_mse_loss(model(data$x), data$y)$item() * mpg_variance
  })
}

fit_model <- function(units1, units2, record_history = FALSE,
                      drop1 = 0.25, drop2 = 0.25) {
  torch_manual_seed(2024)
  model <- make_model(units1, units2, drop1, drop2)
  optimizer <- optim_rmsprop(model$parameters, lr = 0.001)
  history <- matrix(NA_real_, nrow = epochs, ncol = 2,
                    dimnames = list(NULL, c("train", "validation")))
  for (epoch in seq_len(epochs)) {
    model$train()
    for (batch in batch_sets[[epoch]]) {
      optimizer$zero_grad()
      loss <- nnf_mse_loss(model(batch$x), batch$y)
      loss$backward()
      optimizer$step()
    }
    if (record_history) {
      history[epoch, ] <- c(mse_mpg(model, train), mse_mpg(model, val))
    }
  }
  list(model = model, history = history, test_mse = mse_mpg(model, test))
}

base <- fit_model(50, 15, record_history = TRUE)
stopifnot(all(is.finite(base$history)), is.finite(base$test_mse))

# 1(b) Figure 1 — training and validation MSE by epoch

matplot(seq_len(epochs), base$history, type = "b",
        col = c("steelblue", "firebrick"), pch = c(16, 17), lty = 1, lwd = 2,
        xlab = "Epoch", ylab = "MSE (MPG squared)")
legend("topright", legend = c("Training", "Validation"),
       col = c("steelblue", "firebrick"), pch = c(16, 17), lty = 1, bty = "n")

# 1(c) Hidden-layer search

units <- seq(10, 50, by = 10)
results <- data.frame(units1 = rep(units, each = length(units)),
                      units2 = rep(units, times = length(units)),
                      test_mse = NA_real_)

i <- 1L
for (units1 in units) {
  for (units2 in units) {
    results$test_mse[i] <- fit_model(units1, units2)$test_mse
    i <- i + 1L
  }
}

stopifnot(nrow(results) == 25L, !anyDuplicated(results[c("units1", "units2")]),
          all(is.finite(results$test_mse)))

results <- results[order(results$test_mse), ]
best <- results[1, , drop = FALSE]

knitr::kable(results, digits = 4, row.names = FALSE,
             col.names = c("First layer units", "Second layer units", "Test MSE (MPG²)"))

# 1(d) Dropout search

rates <- c(0.10, 0.25, 0.40)
dropout_results <- expand.grid(drop1 = rates, drop2 = rates)
dropout_results$test_mse <- NA_real_

for (i in seq_len(nrow(dropout_results))) {
  dropout_results$test_mse[i] <- fit_model(
    best$units1, best$units2,
    drop1 = dropout_results$drop1[i],
    drop2 = dropout_results$drop2[i]
  )$test_mse
}

stopifnot(nrow(dropout_results) == 9L, all(is.finite(dropout_results$test_mse)))

dropout_results$units1 <- best$units1
dropout_results$units2 <- best$units2
dropout_results <- dropout_results[
  order(dropout_results$test_mse),
  c("units1", "units2", "drop1", "drop2", "test_mse")
]
best_dropout <- dropout_results[1, , drop = FALSE]
stopifnot(isTRUE(all.equal(
  with(dropout_results, test_mse[drop1 == 0.25 & drop2 == 0.25]), best$test_mse
)))

knitr::kable(dropout_results, digits = 4, row.names = FALSE,
             col.names = c("First layer units", "Second layer units",
                           "First dropout", "Second dropout", "Test MSE (MPG²)"))

# ---------------------------------------------------------------------
# Part 2 — Classifying supplied photos (pretrained ResNet-50)
# ---------------------------------------------------------------------

# Find the ZIP file and extract the photos.
zip_path <- "HW5-Images.zip"
if (!file.exists(zip_path)) {
  stop("Place HW5-Images.zip in the same folder as this Quarto file.")
}
image_dir <- tempfile("hw5-images-")
dir.create(image_dir)
unzip(zip_path, exdir = image_dir)
image_files <- list.files(
  image_dir,
  pattern = "\\.(jpg|jpeg)$",
  recursive = TRUE,
  full.names = TRUE,
  ignore.case = TRUE
)
stopifnot(length(image_files) == 6L)

# Get the ImageNet class names from the Amazon S3 JSON mapping.
label_url <- paste0(
  "https://s3.amazonaws.com/deep-learning-models/",
  "image-models/imagenet_class_index.json"
)
class_index <- jsonlite::fromJSON(label_url)
image_labels <- vapply(
  class_index[as.character(0:999)],
  function(entry) gsub("_", " ", entry[[2]]),
  character(1)
)

# Resize, crop, and normalize each photo for ResNet-50.
prepare_image <- function(path) {
  photo <- jpeg::readJPEG(path)
  photo <- transform_to_tensor(photo)
  photo <- transform_resize(photo, size = 256)
  photo <- transform_center_crop(photo, size = c(224, 224))
  transform_normalize(
    photo,
    mean = c(0.485, 0.456, 0.406),
    std = c(0.229, 0.224, 0.225)
  )
}

# Predict all six photos in one batch.
image_batch <- torch_stack(lapply(image_files, prepare_image))
resnet <- model_resnet50(pretrained = TRUE)
resnet$eval()
image_probabilities <- with_no_grad({
  as_array(nnf_softmax(resnet(image_batch), dim = 2))
})

# Select the two highest probabilities for each photo.
top_two <- apply(image_probabilities, 1, function(p) {
  top_indices <- order(p, decreasing = TRUE)[1:2]
  sprintf("%s (%.3f)", image_labels[top_indices], p[top_indices])
})
image_results <- data.frame(
  "Image Name" = basename(image_files),
  "Top Prediction" = top_two[1, ],
  "2nd Prediction" = top_two[2, ],
  check.names = FALSE
)

display_images <- image_results
thumbnails <- vapply(image_files, xfun::base64_uri, character(1))
display_images[["Image Name"]] <- sprintf(
  '<img src="%s" alt="" width="96" style="max-height:72px;object-fit:contain"><br>%s',
  thumbnails,
  htmltools::htmlEscape(display_images[["Image Name"]])
)
display_images[["Top Prediction"]] <- htmltools::htmlEscape(display_images[["Top Prediction"]])
display_images[["2nd Prediction"]] <- htmltools::htmlEscape(display_images[["2nd Prediction"]])
knitr::kable(display_images, format = "html", escape = FALSE, row.names = FALSE)

# ---------------------------------------------------------------------
# Part 3 — Classifying MNIST digits (convolutional networks)
# ---------------------------------------------------------------------

prepare_mnist <- function(dataset) {
  pixels <- torch_tensor(dataset$data, dtype = torch_float())$div_(255)
  list(
    x = pixels$unsqueeze(1)$transpose(1, 2),  # [batch, 1, height, width]
    y = torch_tensor(dataset$targets, dtype = torch_long())
  )
}

mnist_train <- prepare_mnist(mnist_dataset(root = ".", train = TRUE, download = TRUE))
mnist_test <- prepare_mnist(mnist_dataset(root = ".", train = FALSE, download = TRUE))

mnist_block <- function(in_channels, out_channels) {
  nn_sequential(
    nn_conv2d(in_channels, out_channels, kernel_size = 5, padding = 2),
    nn_leaky_relu(negative_slope = 0.01),
    nn_max_pool2d(kernel_size = 2, stride = 2)
  )
}

mnist_head <- function(in_features) {
  nn_sequential(
    nn_flatten(start_dim = 2),
    nn_linear(in_features, 50),
    nn_leaky_relu(negative_slope = 0.01),
    nn_linear(50, 10)
  )
}

make_mnist_a <- function() {
  nn_sequential(
    mnist_block(1, 8),
    mnist_block(8, 16),
    mnist_head(16 * 7 * 7)
  )
}

make_mnist_b <- function() {
  nn_sequential(
    mnist_block(1, 8),
    mnist_head(8 * 14 * 14)
  )
}

mnist_batch_rows <- function(rows) {
  split(rows, ceiling(seq_along(rows) / 256L))
}

fit_mnist <- function(make_cnn, part) {
  torch_manual_seed(2024)
  set.seed(2024)
  model <- make_cnn()
  optimizer <- optim_rmsprop(model$parameters, lr = 0.001)
  loss_fn <- nn_cross_entropy_loss()
  n_train <- mnist_train$x$size(1)
  n_test <- mnist_test$x$size(1)
  model$train()
  for (epoch in seq_len(5)) {
    for (rows in mnist_batch_rows(sample.int(n_train))) {
      optimizer$zero_grad()
      logits <- model(mnist_train$x[rows, , , ])
      loss <- loss_fn(logits, mnist_train$y[rows])
      loss$backward()
      optimizer$step()
    }
    cat(sprintf("Part %s finished epoch %d of 5\n", part, epoch))
  }
  model$eval()
  correct <- with_no_grad({
    total <- 0
    for (rows in mnist_batch_rows(seq_len(n_test))) {
      predicted <- torch_argmax(model(mnist_test$x[rows, , , ]), dim = 2)
      total <- total + (predicted == mnist_test$y[rows])$sum()$item()
    }
    total
  })
  data.frame(
    part = part,
    test_accuracy_pct = 100 * correct / n_test,
    parameters = sum(vapply(model$parameters, function(p) p$numel(), numeric(1)))
  )
}

mnist_results <- rbind(
  fit_mnist(make_mnist_a, "3(a)"),
  fit_mnist(make_mnist_b, "3(b)")
)

mnist_summary <- data.frame(
  Part = mnist_results$part,
  Architecture = c("Two convolution blocks", "One convolution block"),
  Accuracy = sprintf("%.2f%%", mnist_results$test_accuracy_pct),
  Parameters = format(mnist_results$parameters, big.mark = ",", trim = TRUE)
)
knitr::kable(mnist_summary, row.names = FALSE,
             col.names = c("Part", "Architecture", "Test accuracy", "Parameters"))

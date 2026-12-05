# Project 4 — Neural Networks and Image Classification

Three neural network problems in R with `torch` and `torchvision`,
following ISLR (2nd ed.) Chapter 10. A feed-forward network regresses
fuel economy on the `Auto` data, a pretrained ResNet-50 classifies six
supplied photos, and two small convolutional networks are trained and
compared on MNIST digits.

This project was originally one Quarto document (Homework 5), built and
rendered inside Codex. The code in this repo is reproduced verbatim
from that rendered report and assembled into a single script, in the
original order. The only additions are the script's header comment and
its part and section markers.

## The code file

### `code/neural_networks_image_classification.R`

One script in three parts. Every fit uses seed 2024, the RMSprop
optimiser at learning rate 0.001, and batches that are shuffled once
and then reused across models, so the settings are the only thing that
changes between runs.

1. **Predicting fuel economy.** The outcome is `mpg` in `ISLR2::Auto`
   (392 cars after dropping incomplete rows, 7 predictors). The data
   are split into fitting (236), validation (58) and test (98) sets,
   and every variable is scaled with the fitting set's centre and
   spread. The network has two hidden layers with ReLU activations and
   dropout. The base model (50 and 15 units) reaches a test MSE of
   7.1083 MPG². A search over all 25 combinations of layer widths from
   10 to 50 finds the best pair at 50 and 40 units, test MSE 5.8011
   MPG². A dropout search at those widths (rates 0.10, 0.25 and 0.40 in
   each layer, 9 combinations) finds 0.25 and 0.25 best, again 5.8011
   MPG², so tuning the dropout rates does not improve on the width
   search.

   Best five width combinations, ranked by test MSE:

   | First layer | Second layer | Test MSE (MPG²) |
   |---|---|---|
   | 50 | 40 | 5.8011 |
   | 50 | 50 | 5.8911 |
   | 50 | 30 | 6.1212 |
   | 40 | 50 | 6.4571 |
   | 40 | 40 | 6.9938 |

2. **Classifying supplied photos.** Six course-supplied photos are
   resized, centre-cropped to 224 by 224 and normalised, then passed
   in one batch through a pretrained ResNet-50. The two most probable
   ImageNet labels are reported for each photo.

   | Photo | Top prediction | Second prediction |
   |---|---|---|
   | Cactii.jpg | coil (0.131) | mask (0.122) |
   | dog.jpg | Lhasa (0.792) | Tibetan terrier (0.140) |
   | flamingo.jpg | flamingo (0.976) | spoonbill (0.019) |
   | hawk_cropped.jpeg | kite (0.537) | great grey owl (0.240) |
   | pizzaman.jpg | pizza (1.000) | soup bowl (0.000) |
   | SBob.jpg | Band Aid (0.928) | eggnog (0.018) |

   The flamingo and pizza photos are classified with near certainty.
   The cactus photo is the least confident, with the top label at
   0.131, barely ahead of the second.

3. **Classifying MNIST digits.** Two convolutional networks are
   trained for 5 epochs with cross-entropy loss and batch size 256.
   Each convolution block is a 5 by 5 convolution, a leaky ReLU and a
   2 by 2 max pool. Model 3(a) stacks two blocks (8 then 16 channels);
   model 3(b) uses one block (8 channels). Both end in the same head,
   a 50-unit hidden layer and a 10-unit output.

   | Part | Architecture | Test accuracy | Parameters |
   |---|---|---|---|
   | 3(a) | Two convolution blocks | 98.27% | 43,184 |
   | 3(b) | One convolution block | 97.77% | 79,168 |

   The two-block network is both more accurate and smaller. The
   one-block network has more parameters because its larger feature
   maps feed more inputs into the fully connected layer.

## Data

- `Auto`, bundled with the `ISLR2` package.
- MNIST, downloaded by `torchvision` the first time the script runs.
- The six photos come from the course file `HW5-Images.zip`, which is
  not included in this repo. See `data/README.md`.

## Tools

- R with `torch` and `torchvision` (plus `ISLR2`, `jpeg`, `jsonlite`,
  `knitr`)

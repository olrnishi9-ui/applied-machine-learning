# Data notes — Neural Networks and Image Classification

No data files are stored in this repo. Everything the script needs is
fetched or bundled:

- `Auto` — 392 cars after incomplete rows are dropped, bundled with
  the `ISLR2` package. The outcome is `mpg`; the other seven variables
  are the predictors.
- MNIST — 60,000 training and 10,000 test handwritten digits, loaded
  with `torchvision::mnist_dataset(..., download = TRUE)`, which
  downloads the dataset the first time the script runs.
- The six photos for Part 2 come from `HW5-Images.zip`, supplied with
  the course assignment (Cactii.jpg, dog.jpg, flamingo.jpg,
  hawk_cropped.jpeg, pizzaman.jpg, SBob.jpg). The ZIP is course
  material and is not redistributed here. Place it in the same folder
  as the script to run Part 2.
- The ImageNet class names are fetched at run time from the class
  index JSON hosted on Amazon S3, the URL is in the script.

Raw data files in this folder are ignored by git (see the repo
`.gitignore`).

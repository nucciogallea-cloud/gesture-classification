
# Gesture Classification: Simple RNN vs Bidirectional LSTM

An academic deep learning project comparing recurrent neural network architectures for multiclass gesture classification from sequential data.

## Overview

This project implements and compares two PyTorch models:

- A Simple Recurrent Neural Network (RNN).
- A Bidirectional Long Short-Term Memory network (BiLSTM).

Both architectures process gesture sequences represented as time-series features and predict one of four gesture classes.

The project was originally developed using Google Colab, with the dataset stored on Google Drive.

This repository preserves the original academic implementation while organizing the source code into a modular Python package.

No additional training or experimental re-evaluation has been performed for this portfolio version.

## Dataset

The original experiments use a dataset directory named `DYLEM-GRID_Cleaned`, organized into training and test folders.

Each class is represented by a subdirectory containing CSV files.

The custom PyTorch dataset implementation is provided in `src/data/dataset.py`.

### Preprocessing

For each CSV sequence:

1. Load the data using Pandas.
2. Remove rows containing missing values.
3. Convert the remaining values to float32.
4. Truncate sequences longer than 373 timesteps.
5. Apply zero padding to shorter sequences.
6. Convert features and labels to PyTorch tensors.

The model input has the general shape:

`[batch_size, sequence_length, input_features]`

The original models were configured for sequences of up to 373 timesteps. The BiLSTM training script expects 174 features per timestep.

The dataset itself is not distributed with this repository.

## Model Architectures

### 1. Simple RNN

Implemented in `src/models/rnn_model.py`.

| Parameter | Value |
|---|---|
| Architecture | Unidirectional RNN |
| Hidden size | 128 |
| Recurrent layers | 1 |
| Output | 4 classes |
| Classification head | Linear layer |

The final hidden state is passed to a linear classification layer.

### 2. Bidirectional LSTM

Implemented in `src/models/LSTM_bi_2.py`.

| Parameter | Value |
|---|---|
| Architecture | Bidirectional LSTM |
| Hidden size | 192 per direction |
| Recurrent layers | 2 |
| Dropout | 0.25 |
| Output | 4 classes |
| Classification head | Linear → BatchNorm → ReLU → Dropout → Linear |

The BiLSTM processes sequential information in both temporal directions and uses an additional multilayer classification head.

## Training Configuration

| Parameter | Simple RNN | Bidirectional LSTM |
|---|---|---|
| Batch size | 8 | 32 |
| Maximum epochs | 20 | 50 |
| Learning rate | 0.001 | 0.0005 |
| Optimizer | Adam | Adam |
| Loss function | CrossEntropyLoss | CrossEntropyLoss |
| Train/validation split | 80/20 | 80/20 |
| Weight decay | Not explicitly configured | 0.0001 |
| Early stopping | No | Yes, patience 7 |
| LR scheduler | No | ReduceLROnPlateau |
| Gradient clipping | Yes, max norm 5.0 | No |

The training scripts use a random seed of 42 and select CUDA when a compatible GPU is available.

The Simple RNN saves a checkpoint after the final epoch.

The BiLSTM uses validation loss to select its best checkpoint and stops early when validation loss does not improve for seven consecutive epochs.

## Evaluation

The original test scripts evaluate saved model checkpoints on a separate test directory.

They compute:

- Classification accuracy.
- Confusion matrix.

The BiLSTM evaluation script also generates a confusion matrix heatmap using Matplotlib and Seaborn.

Numerical test results are not included in the repository, so no accuracy comparison is claimed here.

## Repository Structure

```text
gesture-classification/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── rnn_model.py
│   │   └── LSTM_bi_2.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── rnn_train.py
│   │   └── Train_bi_2.py
│   └── evaluation/
│       ├── __init__.py
│       ├── rnn_test.py
│       └── test_bi_2.py
├── requirements.txt
├── .gitignore
└── README.md
```

The project separates dataset handling, model definitions, training scripts, and evaluation scripts into dedicated modules.

The original script filenames have been preserved to maintain traceability to the university implementation.

## Installation

Python and the required libraries must be installed.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows CMD:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The main dependencies are:

- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Running the Project

Run the following commands from the repository root directory.

The original scripts were developed for Google Colab.

Training and testing paths refer to locations under:

`/content/drive/MyDrive/`

To execute them in another environment, update the dataset and checkpoint paths accordingly.

### Simple RNN

Training:

```bash
python -m src.training.rnn_train
```

Evaluation:

```bash
python -m src.evaluation.rnn_test
```

### Bidirectional LSTM

Training:

```bash
python -m src.training.Train_bi_2
```

Evaluation:

```bash
python -m src.evaluation.test_bi_2
```

**Important:** Training can be computationally expensive. The evaluation scripts require pretrained checkpoints, which are not included in this repository.

These commands reflect the reorganized Python package structure. Python syntax checks have passed, but full execution, training, and evaluation have not been independently validated in a fresh environment.

## Methodological Limitations

This repository preserves the original university project.

Several limitations should be considered when interpreting future experimental comparisons:

- The two models use different hyperparameters and training strategies, so performance differences cannot be attributed exclusively to the recurrent architecture.
- Zero-padded timesteps are not explicitly masked.
- The BiLSTM classifier uses the output at the last timestep rather than explicitly concatenating the final hidden states of both directions.
- Training and validation are split at the sample level. Subject-independent evaluation is not established by the code.
- The BiLSTM evaluation script uses placeholder class labels in its confusion matrix visualization.
- The original dataset and trained checkpoints are not included.
- No independently reproduced test accuracy values are available in this repository.

## Future Improvements

Potential improvements include:

- Padding-aware recurrent sequence processing.
- Explicit use of both final BiLSTM directional states.
- Standardized training configurations for fairer comparison.
- More detailed per-class evaluation metrics.
- Independent test protocols and reproducibility checks.
- Configurable dataset and checkpoint paths.
- Automated tests for model initialization and input/output tensor shapes.
- Continuous integration for lightweight validation.

## Disclaimer

This repository documents an academic deep learning project.

It is intended for educational and research purposes.

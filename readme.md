# EEG Microstate Analysis for Neurological Disorder Detection

A deep learning pipeline built with PyTorch and MNE-Python to classify neurological states from OpenNeuro EEG datasets (`ds004504`) using a hybrid 1D Convolutional Neural Network and Long Short-Term Memory (CNN-LSTM) architecture.

##  Project Architecture
1. **Preprocessing (`load_real_data.py`)**: Loads EEGLAB `.set` files, applies a 1–40 Hz bandpass filter optimal for microstates, and slices continuous recordings into tensor sequences.
2. **Feature Extraction & Modeling (`model.py`)**: Combines 1D spatial-temporal convolutions for feature extraction with LSTM layers to capture temporal dynamics.
3. **Training & Evaluation (`train.py`)**: Splits data into training/testing sets, minimizes Cross-Entropy Loss using the Adam optimizer, and tracks accuracy.
4. **Inference (`predict.py`)**: Loads saved weights (`eeg_cnn_lstm_model.pth`) to classify unseen EEG segments.

##  Tech Stack
* **Python** / **PyTorch** (Deep Learning framework)
* **MNE-Python** (EEG signal processing)
* **OpenNeuro** (`ds004504` dataset)

### Core Workflow Commands
When running the project from your terminal, use these core commands:

- **Install dependencies** (if not already installed):
  ```bash
  pip install torch mne openneuro-py numpy

- **Train the model**:
  '''bash
  python train.py

- **Run predictions**:
  '''bash
  python predict.py

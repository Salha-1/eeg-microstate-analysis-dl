import numpy as np
import mne

def extract_dummy_microstate_features(num_samples=10, seq_len=1000):
    """
    Simulates the extraction of microstate label time series sequences.
    In a full pipeline, MNE-Microstates computes the GFP peaks and K-means maps 
    to assign each time point to a microstate class (0, 1, 2, or 3 for classes A, B, C, D).
    """
    print("Extracting microstate sequences...")
    
    # Simulating one-hot encoded or class label sequence data: 
    # Shape: (num_samples, 4 channels for classes A-D, seq_len time points)
    X = np.random.rand(num_samples, 4, seq_len).astype(np.float32)
    y = np.random.randint(0, 2, size=(num_samples,)).astype(np.int64) # Binary labels: e.g., 0=Control, 1=Patient
    
    return X, y

if __name__ == "__main__":
    X_data, y_data = extract_dummy_microstate_features()
    print(f"Feature extraction test successful!")
    print(f"Feature tensor shape X: {X_data.shape}")
    print(f"Labels tensor shape y: {y_data.shape}")

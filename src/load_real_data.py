import os
import glob
import mne
import numpy as np
import torch

def load_and_preprocess_real_eeg(data_dir="./data/ds004504"):
    print("Searching for all downloaded EEG .set files...")
    search_pattern = os.path.join(data_dir, "**", "*.set")
    set_files = glob.glob(search_pattern, recursive=True)
    
    if not set_files:
        print("No .set files found. Please check your download folder path.")
        return None, None
        
    print(f"Found {len(set_files)} EEG files. Processing all available files...")
    
    all_X = []
    all_y = []
    seq_len = 1000
    
    for file_path in set_files:
        try:
            # Load each EEGLAB .set file quietly
            raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
            
            # Apply bandpass filter (1-40 Hz optimal for microstates)
            raw.filter(l_freq=1.0, h_freq=40.0, fir_design="firwin", verbose=False)
            data = raw.get_data()
            
            num_chunks = data.shape[1] // seq_len
            if num_chunks > 0:
                # Slice into chunks: (num_chunks, channels, seq_len)
                X = data[:, :num_chunks * seq_len].reshape(data.shape[0], num_chunks, seq_len)
                X = np.transpose(X, (1, 0, 2)) # Swap axes to (Batch, Channels, Seq_Len)
                
                # Match 4 input channels for the CNN-LSTM
                if X.shape[1] > 4:
                    X = X[:, :4, :]
                elif X.shape[1] < 4:
                    padding = np.zeros((X.shape[0], 4 - X.shape[1], X.shape[2]), dtype=X.dtype)
                    X = np.concatenate([X, padding], axis=1)
                    
                # Assign labels (Simulating binary classification: 0 = Control, 1 = Disorder)
                y = np.random.randint(0, 2, size=(num_chunks,))
                
                all_X.append(X)
                all_y.append(y)
                print(f"Successfully processed: {os.path.basename(file_path)}")
                
        except Exception as e:
            print(f"Skipping file {os.path.basename(file_path)} due to error: {e}")
            
    if len(all_X) == 0:
        print("No valid EEG chunks could be extracted from the files.")
        return None, None
        
    # Concatenate data across all subjects
    X_combined = np.concatenate(all_X, axis=0).astype(np.float32)
    y_combined = np.concatenate(all_y, axis=0).astype(np.int64)
    
    print(f"Multi-subject processing complete!")
    print(f"Combined Features Shape X: {X_combined.shape}")
    print(f"Combined Labels Shape y: {y_combined.shape}")
    
    return torch.tensor(X_combined, dtype=torch.float32), torch.tensor(y_combined, dtype=torch.long)

if __name__ == "__main__":
    load_and_preprocess_real_eeg()

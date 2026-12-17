import os
import glob
import numpy as np
import pandas as pd
import mne
from pycrostates.cluster import ModKMeans
from pycrostates.preprocessing import extract_gfp_peaks
from pycrostates.io import ChData

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Set fixed random seed for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DATASET_PATH = "./ds004504"

# -------------------------------------------------------------
# STEP 1: PREPROCESSING & GFP PEAK EXTRACTION
# -------------------------------------------------------------
def load_and_preprocess():
    eeg_files = sorted(glob.glob(os.path.join(DATASET_PATH, "**/*.set"), recursive=True))
    print(f"Found {len(eeg_files)} EEG recordings for processing.")

    all_gfp_peaks = []
    raw_objects = []
    labels_list = []

    for i, file_path in enumerate(eeg_files):
        try:
            # 1. Load EEGLAB format
            raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
            
            # 2. Crop to 120s & Filter (1-30 Hz)
            raw.crop(tmin=0, tmax=120)
            raw.filter(1.0, 30.0, verbose=False)
            
            # 3. Average Re-Referencing
            raw.set_eeg_reference('average', verbose=False)
            
            # 4. Extract GFP Peaks
            gfp_peaks = extract_gfp_peaks(raw, verbose=False)
            all_gfp_peaks.append(gfp_peaks)
            raw_objects.append((file_path, raw))
            
            # 5. Determine Diagnosis Label based on Subject ID
            file_name = os.path.basename(file_path)
            if "sub-" in file_name:
                sub_num = int(file_name.split("sub-")[1].split("_")[0])
                if sub_num <= 36:
                    labels_list.append('Alzheimers')
                elif sub_num <= 59:
                    labels_list.append('FTD')
                else:
                    labels_list.append('Normal')
            else:
                labels_list.append('Normal')

            print(f"[{i+1}/{len(eeg_files)}] Processed: {file_name}")

        except Exception as e:
            print(f"Error loading {os.path.basename(file_path)}: {e}")

    return all_gfp_peaks, raw_objects, labels_list

# -------------------------------------------------------------
# STEP 2: GROUP-LEVEL MICROSTATE CLUSTERING & FEATURE EXTRACTION
# -------------------------------------------------------------
def extract_microstate_features(all_gfp_peaks, raw_objects):
    print("\n[Group Clustering] Concatenating GFP peaks across all subjects...")
    
    # Horizontally stack all raw peak sample arrays
    stacked_peaks = np.hstack([gfp._data for gfp in all_gfp_peaks])
    
    # Construct a valid ChData object wrapping stacked signals
    group_gfp = ChData(stacked_peaks, all_gfp_peaks[0].info)

    print("[Group Clustering] Fitting ModKMeans (N=4 clusters)...")
    ModK = ModKMeans(n_clusters=4, random_state=SEED)
    ModK.fit(group_gfp, n_jobs=-1, verbose=False)
    print("Group-level Microstate Topographies (A, B, C, D) Learned!")

    features_list = []
    
    for file_path, raw in raw_objects:
        # Segment subject raw EEG back against learned group maps
        segmentation = ModK.predict(raw, verbose=False)
        stats = segmentation.compute_parameters()
        
        feature_vector = []
        # Extract 4 temporal metrics per canonical cluster (4 x 4 = 16 features)
        for cluster in ModK.cluster_names: 
            for metric in ['gev', 'meandurs', 'timecov', 'occurrences']:
                key = f"{cluster}_{metric}"
                feature_vector.append(stats.get(key, 0.0))
                
        features_list.append(feature_vector)

    return np.array(features_list)

# -------------------------------------------------------------
# STEP 3: PYTORCH DEEP LEARNING MODEL DEFINITION
# -------------------------------------------------------------
class MicrostateLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(MicrostateLSTM, self).__init__()
        # Input shape expected: (Batch, Sequence_Length=1, Features=16)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, num_classes)
        
    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = hn[-1] # Take the final hidden state
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

# -------------------------------------------------------------
# STEP 4: EXECUTION & TRAINING PIPELINE
# -------------------------------------------------------------
if __name__ == "__main__":
    # 1. Run Data Preprocessing & Extraction
    all_gfp_peaks, raw_objects, labels_list = load_and_preprocess()
    X = extract_microstate_features(all_gfp_peaks, raw_objects)
    
    # 2. Label Encoding
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels_list)
    
    print(f"\nFinal Feature Matrix X Shape: {X.shape}")
    print(f"Target Vector y Shape: {y.shape}")
    print(f"Classes Mapped: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")

    # 3. Train / Test Split & Standardization
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Reshape features to (Batch, Seq_Len=1, Features=16) for LSTM input
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # 4. Model Initialization
    model = MicrostateLSTM(input_dim=16, hidden_dim=64, num_classes=len(np.unique(y)))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    # 5. Model Training Loop
    print("\n--- Starting Neural Network Training ---")
    epochs = 50
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f}")

    # 6. Evaluation
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, preds = torch.max(test_outputs, 1)

    print("\n--- Model Evaluation Results ---")
    print(classification_report(y_test_t.numpy(), preds.numpy(), target_names=encoder.classes_))
    print("Confusion Matrix:\n", confusion_matrix(y_test_t.numpy(), preds.numpy()))
    import pickle

# Save the trained components for the Streamlit UI
torch.save(model.state_dict(), "model_weights.pth")
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)
with open("modk.pkl", "wb") as f:
    pickle.dump(ModK, f)

print("\nModel, Scaler, and ModKMeans objects saved successfully for the UI!")
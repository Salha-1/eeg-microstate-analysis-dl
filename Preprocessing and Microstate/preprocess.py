import glob
import mne

# 1. Automatically find any EEG raw file (e.g., BrainVision .vhdr, EEGLAB .set, or EDF) in your downloaded dataset
search_pattern = "./data/ds004504/**/*.vhdr"  # Change to **/*.set or **/*.edf if ds004504 uses a different format
matching_files = glob.glob(search_pattern, recursive=True)

if not matching_files:
    # Fallback search for .set files if .vhdr wasn't found
    matching_files = glob.glob("./data/ds004504/**/*.set", recursive=True)

print(f"Found {len(matching_files)} EEG files.")
if len(matching_files) > 0:
    file_path = matching_files[0]  # Take the first subject's file as a test
    print(f"Loading file: {file_path}")

    # 2. Load raw data based on file extension
    if file_path.endswith(".vhdr"):
        raw = mne.io.read_raw_brainvision(file_path, preload=True)
    elif file_path.endswith(".set"):
        raw = mne.io.read_raw_eeglab(file_path, preload=True)
    elif file_path.endswith(".edf"):
        raw = mne.io.read_raw_edf(file_path, preload=True)

    # 3. Preprocessing steps
    print("Setting montage and applying filters...")
    raw.set_montage("standard_1020", on_missing="warn")
    
    # Bandpass filter (1 - 40 Hz for microstates)
    raw.filter(l_freq=1.0, h_freq=40.0, fir_design="firwin")
    
    # Notch filter (50 Hz power line noise)
    raw.notch_filter(freqs=[50.0], fir_design="firwin")

    print("Preprocessing successful! Shape:", raw.get_data().shape)
else:
    print("Error: No EEG data files found. Please check your data folder path.")

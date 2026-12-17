import torch
from model import EEGMicrostateCNN_LSTM
from load_real_data import load_and_preprocess_real_eeg

def run_prediction():
    print("Loading saved model weights...")
    
    # 1. Initialize model architecture
    model = EEGMicrostateCNN_LSTM(num_classes=2, hidden_dim=64)
    
    # 2. Load trained weights safely
    try:
        model.load_state_dict(torch.load("eeg_cnn_lstm_model.pth"))
        model.eval() # Set model to evaluation mode
        print("Model weights loaded successfully!")
    except Exception as e:
        print(f"Could not load model weights: {e}. Please run train.py first.")
        return
        
    # 3. Load a batch of real EEG data to test prediction on
    X_tensor, _ = load_and_preprocess_real_eeg()
    
    if X_tensor is None or len(X_tensor) == 0:
        print("No EEG data available for prediction.")
        return
        
    # Take the first sample/batch for inference
    sample_input = X_tensor[:2] # Taking 2 samples
    
    print("Running inference on sample EEG sequences...")
    with torch.no_grad():
        outputs = model(sample_input)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted_classes = torch.max(outputs, 1)
        
    # 4. Display results
    class_names = ["Control", "Clinical Disorder"]
    for i in range(len(predicted_classes)):
        pred_label = class_names[predicted_classes[i].item()]
        confidence = probabilities[i][predicted_classes[i]].item() * 100
        print(f"Sample {i+1} Prediction: --> **{pred_label}** (Confidence: {confidence:.2f}%)")

if __name__ == "__main__":
    run_prediction()

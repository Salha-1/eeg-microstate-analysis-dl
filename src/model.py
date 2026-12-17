import torch
import torch.nn as nn

class EEGMicrostateCNN_LSTM(nn.Module):
    def __init__(self, num_classes=2, hidden_dim=64, lstm_layers=2):
        super(EEGMicrostateCNN_LSTM, self).__init__()
        
        # 1D Convolutional layers to extract local patterns from microstate time series
        self.conv1 = nn.Conv1d(in_channels=4, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        
        # LSTM layers to capture long-term temporal dependencies across microstate sequences
        self.lstm = nn.LSTM(
            input_size=64, 
            hidden_size=hidden_dim, 
            num_layers=lstm_layers, 
            batch_first=True, 
            bidirectional=True
        )
        
        # Fully connected classification head (outputting logits for classes, e.g., Control vs Patient)
        self.fc = nn.Linear(hidden_dim * 2, num_classes) # Multiplied by 2 because LSTM is bidirectional
        
    def forward(self, x):
        # Expected input shape: (batch_size, channels=4, sequence_length)
        
        # CNN Feature Extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Reshape for LSTM: (batch_size, sequence_length, features)
        x = x.permute(0, 2, 1)
        
        # LSTM Temporal Modeling
        lstm_out, (hn, cn) = self.lstm(x)
        
        # Take the output from the last time step
        out = lstm_out[:, -1, :]
        
        # Classification
        out = self.fc(out)
        return out

# --- Test the model with dummy tensor data ---
if __name__ == "__main__":
    # Create a dummy batch: Batch size = 4, 4 microstate classes, 1000 time points
    dummy_input = torch.randn(4, 4, 1000)
    
    model = EEGMicrostateCNN_LSTM(num_classes=2)
    output = model(dummy_input)
    
    print("Model architecture test successful!")
    print(f"Output shape (Batch Size, Classes): {output.shape}")

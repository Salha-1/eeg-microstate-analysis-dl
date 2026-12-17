import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from model import EEGMicrostateCNN_LSTM
from load_real_data import load_and_preprocess_real_eeg

def train_and_evaluate():
    print("Preparing data for training and evaluation...")
    
    # 1. Load real preprocessed EEG tensors
    X_tensor, y_tensor = load_and_preprocess_real_eeg()
    
    if X_tensor is None or y_tensor is None or len(X_tensor) < 2:
        print("Not enough samples to perform train-test split. Please check data.")
        return
        
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # 2. Split dataset into 80% Training and 20% Testing
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
    
    # 3. Initialize Model, Loss, and Optimizer
    model = EEGMicrostateCNN_LSTM(num_classes=2, hidden_dim=64)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 4. Training Loop with Epochs
    epochs = 10
    print("Starting training phase...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)
            
        epoch_loss = epoch_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{epochs}] - Training Loss: {epoch_loss:.4f}")
        
    # 5. Evaluation Phase on Test Set
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            
    test_acc = (correct / total) * 100 if total > 0 else 0.0
    print(f"\nEvaluation Complete! Test Accuracy: {test_acc:.2f}%")
    
    # 6. Save Model Weights
    torch.save(model.state_dict(), "eeg_cnn_lstm_model.pth")
    print("Trained model successfully saved as 'eeg_cnn_lstm_model.pth'!")

if __name__ == "__main__":
    train_and_evaluate()

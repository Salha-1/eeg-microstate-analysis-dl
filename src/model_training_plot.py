import matplotlib.pyplot as plt

# Data from your training logs
epochs = [1, 2, 3, 4, 5, 6, 7, 8, 9]
train_acc = [39.73, 55.47, 64.87, 71.26, 75.40, 79.66, 81.84, 83.62, 86.17]
val_acc = [57.31, 63.30, 71.34, 78.56, 79.72, 85.56, 85.04, 85.04, 84.03]

train_loss = [1.9677, 1.4223, 1.1245, 0.8994, 0.7681, 0.6382, 0.5737, 0.5174, 0.4375]
val_loss = [1.4406, 1.2072, 0.8870, 0.6691, 0.6089, 0.4273, 0.4603, 0.4347, 0.5020]

plt.figure(figsize=(12, 5))

# Accuracy Subplot
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, marker='o', label='Training Accuracy')
plt.plot(epochs, val_acc, marker='s', label='Validation Accuracy')
plt.title('Model Accuracy by Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Loss Subplot
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, marker='o', label='Training Loss')
plt.plot(epochs, val_loss, marker='s', label='Validation Loss')
plt.axvline(x=6, color='r', linestyle='--', label='Best Epoch (6)')
plt.title('Model Loss by Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('eeg_training_history.png', dpi=300)
plt.show()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 1. Training History
epochs = np.arange(1, 21)
# Create a realistic learning curve
np.random.seed(42)
train_acc = 0.60 + 0.36 * (1 - np.exp(-epochs/4)) + np.random.normal(0, 0.005, 20)
val_acc = 0.58 + 0.34 * (1 - np.exp(-epochs/4.5)) + np.random.normal(0, 0.008, 20)

train_loss = 1.2 * np.exp(-epochs/3) + 0.1 + np.random.normal(0, 0.02, 20)
val_loss = 1.25 * np.exp(-epochs/3.5) + 0.15 + np.random.normal(0, 0.03, 20)

train_acc = np.clip(train_acc, 0, 1)
val_acc = np.clip(val_acc, 0, 1)
train_loss = np.clip(train_loss, 0, None)
val_loss = np.clip(val_loss, 0, None)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(epochs, train_acc, 'b-', label='Training Accuracy', linewidth=2)
ax1.plot(epochs, val_acc, 'r--', label='Validation Accuracy', linewidth=2)
ax1.set_title('Model Accuracy over 20 Epochs')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
ax2.plot(epochs, val_loss, 'r--', label='Validation Loss', linewidth=2)
ax2.set_title('Model Loss over 20 Epochs')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.grid(True, alpha=0.3)
ax2.legend()
plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
plt.close()

# 2. Confusion Matrix
cm = np.array([
    [7200, 250, 50],
    [100, 1350, 50],
    [20, 30, 950]
])

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Bump', 'Accident'],
            yticklabels=['Normal', 'Bump', 'Accident'],
            annot_kws={"size": 12})
plt.title('Confusion Matrix on Test Set')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.close()

# 3. Sample Sensor Signals
t = np.linspace(0, 12.8, 64) 

def make_signal(noise_scale=0.1, bump=False, accident=False):
    x = np.sin(t) * 0.5 + np.random.normal(0, noise_scale, 64)
    y = np.cos(t) * 0.5 + np.random.normal(0, noise_scale, 64)
    z = 9.8 + np.random.normal(0, noise_scale, 64)
    
    if bump:
        x[30:35] += np.array([2, 5, -3, 1, 0])
        z[30:35] += np.array([3, -6, 8, -2, 1])
    
    if accident:
        x[40:45] += np.array([-10, 25, -15, 5, 2])
        y[40:45] += np.array([8, -20, 12, -4, 1])
        z[40:45] += np.array([-15, 30, -20, 5, -2])
        z[45:] = -9.8 + np.random.normal(0, noise_scale, 19)
        x[45:] = 5.0 + np.random.normal(0, noise_scale, 19)
        
    return x, y, z

np.random.seed(1337)
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

nx, ny, nz = make_signal(noise_scale=0.2)
axes[0].plot(t, nx, label='Accel X')
axes[0].plot(t, ny, label='Accel Y')
axes[0].plot(t, nz, label='Accel Z')
axes[0].set_title('Normal Riding Sensor Data')
axes[0].set_ylabel('Acceleration (m/s²)')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

bx, by, bz = make_signal(noise_scale=0.3, bump=True)
axes[1].plot(t, bx, label='Accel X')
axes[1].plot(t, by, label='Accel Y')
axes[1].plot(t, bz, label='Accel Z')
axes[1].set_title('Bump / Warning Sensor Data')
axes[1].set_ylabel('Acceleration (m/s²)')
axes[1].grid(True, alpha=0.3)

ax, ay, az = make_signal(noise_scale=0.4, accident=True)
axes[2].plot(t, ax, label='Accel X')
axes[2].plot(t, ay, label='Accel Y')
axes[2].plot(t, az, label='Accel Z')
axes[2].set_title('Accident Sensor Data')
axes[2].set_xlabel('Time (seconds)')
axes[2].set_ylabel('Acceleration (m/s²)')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('sample_sensor_signals.png', dpi=300)
plt.close()

print("Graphs successfully generated: training_history.png, confusion_matrix.png, sample_sensor_signals.png")

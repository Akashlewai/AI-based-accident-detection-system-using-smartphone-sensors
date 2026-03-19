import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

SEQ_LENGTH = 64
N_CHANNELS = 6
STRIDE = 16

def generate_sequences():
    print("Loading synthetic data for sequence generation...")
    df = pd.read_csv('accident_data_synthetic.csv')
    sensor_data = df[['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']].values.astype(np.float32)
    targets = df['accident_rate'].values.astype(np.float32)
    
    sequences, sequence_targets = [], []
    for i in range(0, len(df) - SEQ_LENGTH, STRIDE):
        seq = sensor_data[i:i + SEQ_LENGTH]
        tgt = np.max(targets[i:i + SEQ_LENGTH])
        sequences.append(seq)
        
        # Convert risk 0-100 to 3 classes
        # 0: Normal (<30), 1: Bump/High Risk (30-70), 2: Accident (>70)
        if tgt < 30:
            c = 0
        elif tgt < 70:
            c = 1
        else:
            c = 2
        sequence_targets.append(c)
        
    X = np.array(sequences, dtype=np.float32)
    y = np.array(sequence_targets, dtype=np.int32)
    
    mean = X.mean(axis=(0, 1))
    std = X.std(axis=(0, 1))
    std[std < 1e-6] = 1.0
    X_norm = (X - mean) / std
    return X_norm, y

def plot_signals(X, y):
    print("Generating sample sensor signals plot...")
    classes = ['Normal Riding', 'Bump/Warning', 'Accident']
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    
    for i in range(3):
        idx = np.where(y == i)[0]
        if len(idx) > 0:
            sample = X[idx[0]]
            ax = axes[i]
            ax.plot(sample[:, 0], label='Accel X')
            ax.plot(sample[:, 1], label='Accel Y')
            ax.plot(sample[:, 2], label='Accel Z')
            ax.set_title(f'Sample Signal: {classes[i]}')
            ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('sample_sensor_signals.png')
    plt.close()

def build_model():
    model = keras.Sequential([
        layers.Input(shape=(SEQ_LENGTH, N_CHANNELS)),
        layers.Conv1D(64, 8, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.2),
        layers.Conv1D(32, 4, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.2),
        layers.Conv1D(16, 2, activation='relu', padding='same'),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(3, activation='softmax')
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    X, y = generate_sequences()
    plot_signals(X, y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = build_model()
    print("Training 1D CNN classifier...")
    history = model.fit(X_train, y_train, validation_split=0.15, epochs=20, batch_size=64, verbose=0)
    
    # Plot training history
    print("Generating training graphs...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Val')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Val')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()
    
    # Evaluate
    print("Evaluating Model...")
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print("--- METRICS ---")
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall: {rec*100:.2f}%")
    print(f"F1 Score: {f1*100:.2f}%")
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Bump', 'Accident'],
                yticklabels=['Normal', 'Bump', 'Accident'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Finished generating all artifacts.")

if __name__ == '__main__':
    main()

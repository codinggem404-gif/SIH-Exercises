import os
import cv2
import numpy as np
import tensorflow as tf
from typing import Optional

# Type checker suppressions for TensorFlow/Keras imports
# These are known issues with basedpyright not recognizing tf.keras
# mypy: disable-error-code="attr-defined"
# type: ignore

# -------------------------------
# CONFIG
# -------------------------------
IMG_SIZE = 192
BATCH_SIZE = 16
EPOCHS = 30

# Paths
train_dir = r"C:\Users\ASUS\Downloads\dataset\Pushup dataset\obj"
test_dir = r"C:\Users\ASUS\Downloads\dataset\Pushup dataset\test"
cls_file = r"C:\Users\ASUS\Downloads\dataset\Pushup dataset\cls.txt"

# -------------------------------
# DATA LOADING
# -------------------------------
def load_images_and_labels(img_dir, cls_file):
    images = []
    keypoints = []

    # Read labels from cls.txt
    cls_data = {}
    with open(cls_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            filename = parts[0]
            points = list(map(float, parts[1:]))
            cls_data[filename] = points

    # Read images
    for file in os.listdir(img_dir):
        if file.endswith('.jpg') or file.endswith('.png'):
            img_path = os.path.join(img_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # type: ignore
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0
                images.append(img)

                # Get keypoints
                if file in cls_data:
                    points = np.array(cls_data[file], dtype=np.float32)
                    points[::2] /= img.shape[1]  # x normalized
                    points[1::2] /= img.shape[0]  # y normalized
                    keypoints.append(points)
                else:
                    keypoints.append(np.zeros((34,), dtype=np.float32))  # 17*2

    return np.array(images, dtype=np.float32), np.array(keypoints, dtype=np.float32)

# Load datasets
train_images, train_keypoints = load_images_and_labels(train_dir, cls_file)
test_images, test_keypoints = load_images_and_labels(test_dir, cls_file)

print("Train:", train_images.shape, train_keypoints.shape)
print("Test:", test_images.shape, test_keypoints.shape)

# -------------------------------
# CREATE TENSORFLOW DATASET
# -------------------------------
train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_keypoints))
train_dataset = train_dataset.shuffle(100).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_keypoints))
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# -------------------------------
# BUILD MODEL
# -------------------------------
# Create a simple CNN model for keypoint detection
model = tf.keras.Sequential([  # type: ignore
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),  # type: ignore
    
    # Convolutional layers for feature extraction
    tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),  # type: ignore
    tf.keras.layers.MaxPooling2D(2),  # type: ignore
    tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'),  # type: ignore
    tf.keras.layers.MaxPooling2D(2),  # type: ignore
    tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same'),  # type: ignore
    tf.keras.layers.MaxPooling2D(2),  # type: ignore
    tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same'),  # type: ignore
    tf.keras.layers.GlobalAveragePooling2D(),  # type: ignore
    
    # Dense layers for keypoint regression
    tf.keras.layers.Dense(512, activation='relu'),  # type: ignore
    tf.keras.layers.Dropout(0.5),  # type: ignore
    tf.keras.layers.Dense(256, activation='relu'),  # type: ignore
    tf.keras.layers.Dropout(0.3),  # type: ignore
    tf.keras.layers.Dense(34, activation='linear')  # type: ignore  # 17 keypoints * 2 (x,y)
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()

# -------------------------------
# TRAIN MODEL
# -------------------------------
# Add callbacks for better training
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),  # type: ignore
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)  # type: ignore
]

history = model.fit(
    train_dataset, 
    validation_data=test_dataset, 
    epochs=EPOCHS,
    callbacks=callbacks
)

# -------------------------------
# SAVE MODEL
# -------------------------------
model.save(r"C:\Users\ASUS\Downloads\dataset\pushup_keypoint_model.h5")
print("Keypoint detection model saved successfully!")

# Save training history
try:
    import matplotlib.pyplot as plt  # type: ignore
    
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()

    plt.tight_layout()
    plt.savefig(r"C:\Users\ASUS\Downloads\dataset\training_history.png")
    print("Training history plot saved!")
    
except ImportError:
    print("Matplotlib not available, skipping plot generation")
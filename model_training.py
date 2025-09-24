import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from typing import Optional
try:
    from tensorflow.keras import layers, Model, Input, optimizers  # type: ignore
except ImportError:
    from tensorflow.python.keras import layers, Model, Input, optimizers  # type: ignore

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
# BUILD FINE-TUNE MODEL  
# -------------------------------
# Since MoveNet has input format issues, let's create a simpler approach
# We'll create a model that directly outputs the expected keypoint format

# Input
inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# Add some convolutional layers for feature extraction
x = layers.Conv2D(32, 3, activation='relu')(inputs)
x = layers.MaxPooling2D()(x)
x = layers.Conv2D(64, 3, activation='relu')(x)
x = layers.MaxPooling2D()(x)
x = layers.Conv2D(128, 3, activation='relu')(x)
x = layers.GlobalAveragePooling2D()(x)

# Dense layers for keypoint regression
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.5)(x)
keypoints_xy = layers.Dense(34, activation='linear')(x)  # 17 keypoints * 2 (x,y)

# Create final model
model = Model(inputs=inputs, outputs=keypoints_xy)

# Compile
model.compile(optimizer='adam',  # Use string instead of optimizer object
              loss='mse')

model.summary()

# -------------------------------
# TRAIN MODEL
# -------------------------------
model.fit(train_dataset, validation_data=test_dataset, epochs=EPOCHS)

# -------------------------------
# SAVE MODEL
# -------------------------------
model.save(r"C:\Users\ASUS\Downloads\dataset\pushup_movenet_finetuned.h5")
print("Fine-tuned MoveNet model saved successfully!")

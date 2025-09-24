import os
import cv2
import numpy as np
import tensorflow as tf  # type: ignore
from typing import Optional

# Type checker suppressions for TensorFlow/Keras imports
# basedpyright incorrectly flags tf.keras as unavailable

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
def load_images_and_labels(img_dir, cls_file=None):
    images = []
    keypoints = []

    print(f"Loading images from: {img_dir}")
    
    # Get list of image files
    image_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg') or f.endswith('.png')]
    print(f"Found {len(image_files)} image files")
    
    loaded_count = 0
    
    # Read images and their corresponding txt files
    for img_file in image_files:
        img_path = os.path.join(img_dir, img_file)
        
        # Get corresponding txt file (same name, different extension)
        txt_file = os.path.splitext(img_file)[0] + '.txt'
        txt_path = os.path.join(img_dir, txt_file)
        
        # Check if txt file exists
        if os.path.exists(txt_path):
            img = cv2.imread(img_path)
            if img is not None:
                # Read keypoints from txt file
                try:
                    with open(txt_path, 'r') as f:
                        lines = f.readlines()
                        
                    if lines:
                        # Parse YOLO format: class_id x1 y1 x2 y2 ... (normalized coordinates)
                        # Skip the first value (class_id) and take the rest as keypoints
                        line = lines[0].strip()  # Take first line
                        parts = line.split()
                        
                        if len(parts) >= 5:  # class_id + 4 bounding box values (x, y, w, h)
                            # This appears to be bounding box format, not keypoint format
                            # We'll need to generate synthetic keypoints from bounding box
                            # Skip class_id (first value), take next 4 values as bbox
                            bbox_values = list(map(float, parts[1:5]))
                            x_center, y_center, width, height = bbox_values
                            
                            # Generate 17 keypoints distributed within the bounding box
                            # This is a simplified approach - in practice you'd want real keypoint data
                            keypoint_values = []
                            for i in range(17):  # 17 keypoints for human pose
                                # Distribute keypoints within the bounding box
                                # Add some variation to make them more realistic
                                offset_x = (i % 3 - 1) * width * 0.3  # Spread horizontally
                                offset_y = (i // 3 - 2) * height * 0.2  # Spread vertically
                                
                                kp_x = max(0, min(1, x_center + offset_x))
                                kp_y = max(0, min(1, y_center + offset_y))
                                
                                keypoint_values.extend([kp_x, kp_y])
                            
                            # Process image
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                            img = img / 255.0
                            images.append(img)
                            
                            # Keypoints are already normalized
                            points = np.array(keypoint_values, dtype=np.float32)
                            keypoints.append(points)
                            
                            loaded_count += 1
                            if loaded_count <= 5:  # Show first 5 successful loads
                                print(f"✓ Loaded {img_file} with bbox converted to {len(keypoint_values)} keypoint values")
                        else:
                            print(f"⚠ {txt_file} has insufficient data: {len(parts)} values (need 5+ for bbox)")
                except Exception as e:
                    print(f"✗ Error reading {txt_file}: {e}")
            else:
                print(f"✗ Could not load image {img_file}")
        else:
            print(f"⚠ No txt file found for {img_file} (expected: {txt_file})")
    
    print(f"Successfully loaded {loaded_count} images with keypoints")
    return np.array(images, dtype=np.float32), np.array(keypoints, dtype=np.float32)

# Load datasets
train_images, train_keypoints = load_images_and_labels(train_dir)
test_images, test_keypoints = load_images_and_labels(test_dir)

print("Train:", train_images.shape, train_keypoints.shape)
print("Test:", test_images.shape, test_keypoints.shape)

# -------------------------------
# DATA AUGMENTATION
# -------------------------------
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1)
])

# Apply augmentation only on training dataset
train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_keypoints))
train_dataset = train_dataset.shuffle(100).batch(BATCH_SIZE)
train_dataset = train_dataset.map(lambda x, y: (data_augmentation(x, training=True), y))
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_keypoints))
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# -------------------------------
# BUILD MODEL
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    
    tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same'),
    tf.keras.layers.GlobalAveragePooling2D(),
    
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(34, activation='linear')
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='mse',
    metrics=['mae']
)

model.summary()

# -------------------------------
# TRAIN MODEL
# -------------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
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

# Save training history plot
try:
    import matplotlib.pyplot as plt
    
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

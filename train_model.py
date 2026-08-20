import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os
import json

# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 4

CLASS_NAMES = ['punjab', 'gujarat', 'rajasthan', 'kerala']

# ================= DATA =================
def create_data_generators(train_dir, val_dir, img_size, batch_size):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    return train_generator, val_generator

# ================= MODEL =================
def build_model(num_classes, img_size):

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(img_size[0], img_size[1], 3)
    )

    # Freeze ALL layers
    for layer in base_model.layers:
        layer.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model, base_model

# ================= TRAIN =================
def train_model(model, train_generator, val_generator):

    model.compile(
        optimizer=Adam(learning_rate=0.0001),   # ✅ FIXED LR
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_generator,
        epochs=15,
        validation_data=val_generator,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(patience=3)
        ]
    )

    return history

# ================= FINE TUNE =================
def fine_tune_model(model, base_model, train_generator, val_generator):

    print("Starting fine-tuning...")

    # Unfreeze LAST 20 layers
    for layer in base_model.layers[-20:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_generator,
        epochs=15,
        validation_data=val_generator,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(patience=3)
        ]
    )

    return history

# ================= MAIN =================
def main():

    os.makedirs('models', exist_ok=True)

    train_dir = 'data/train'
    val_dir = 'data/validation'

    train_generator, val_generator = create_data_generators(
        train_dir, val_dir, IMG_SIZE, BATCH_SIZE
    )

    print(f"Training images: {train_generator.samples}")
    print(f"Validation images: {val_generator.samples}")

    model, base_model = build_model(NUM_CLASSES, IMG_SIZE)

    # Phase 1
    history1 = train_model(model, train_generator, val_generator)

    # Phase 2
    history2 = fine_tune_model(model, base_model, train_generator, val_generator)

    # Save model
    model.save('models/final_model.h5')

    with open('models/class_names.json', 'w') as f:
        json.dump(CLASS_NAMES, f)

    print("🔥 Training complete!")

if __name__ == "__main__":
    main()
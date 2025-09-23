import os
import numpy as np
import random
from PIL import Image, ImageEnhance
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Flatten, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import VGG16
from sklearn.utils import shuffle
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc


# Directories
train_dir = 'D:/Data analytics/DL Project/Brain tumor/uploads/MRI Images/Training'
test_dir  = 'D:/Data analytics/DL Project/Brain tumor/uploads/MRI Images/Testing'
MODEL_PATH = "brain_tumor_model.h5"
IMAGE_SIZE = 128  # Image size for training
batch_size = 20
epochs = 5

# Check if model already exists
if os.path.exists(MODEL_PATH):
    print("Model already trained. Loading existing model...")
    model = load_model(MODEL_PATH)
else:
    print("No saved model found. Training a new model...")

    # Load and shuffle train data
    train_paths, train_labels = [], []
    for label in os.listdir(train_dir):
        for image in os.listdir(os.path.join(train_dir, label)):
            train_paths.append(os.path.join(train_dir, label, image))
            train_labels.append(label)
    train_paths, train_labels = shuffle(train_paths, train_labels)

    # Load and shuffle test data
    test_paths, test_labels = [], []
    for label in os.listdir(test_dir):
        for image in os.listdir(os.path.join(test_dir, label)):
            test_paths.append(os.path.join(test_dir, label, image))
            test_labels.append(label)
    test_paths, test_labels = shuffle(test_paths, test_labels)

    # Image augmentation function
    def augment_image(image):
        image = Image.fromarray(np.uint8(image))
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        return np.array(image) / 255.0

    # Load images and apply augmentation
    def open_images(paths):
        images = []
        for path in paths:
            img = load_img(path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
            img = augment_image(np.array(img))
            images.append(img)
        return np.array(images)

    # Encode labels
    def encode_label(labels):
        unique_labels = os.listdir(train_dir)
        return np.array([unique_labels.index(label) for label in labels])

    # Data generator
    def datagen(paths, labels, batch_size=12, epochs=1):
        for _ in range(epochs):
            for i in range(0, len(paths), batch_size):
                batch_paths = paths[i:i + batch_size]
                batch_images = open_images(batch_paths)
                batch_labels = encode_label(labels[i:i + batch_size])
                yield batch_images, batch_labels

    # Build model
    base_model = VGG16(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), include_top=False, weights='imagenet')
    for layer in base_model.layers:
        layer.trainable = False
    base_model.layers[-2].trainable = True
    base_model.layers[-3].trainable = True
    base_model.layers[-4].trainable = True

    model = Sequential([
        Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        base_model,
        Flatten(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(len(os.listdir(train_dir)), activation='softmax')
    ])

    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['sparse_categorical_accuracy'])

    steps = int(len(train_paths) / batch_size)
    history = model.fit(datagen(train_paths, train_labels, batch_size=batch_size, epochs=epochs),
                        epochs=epochs, steps_per_epoch=steps)

    # Save the trained model
    model.save(MODEL_PATH)
    print(f"Model trained and saved as {MODEL_PATH}")

# At this point, 'model' is ready for predictions, either loaded or freshly trained

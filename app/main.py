# Enhanced main.py with Transfer Learning, Augmentation, and Preprocessing
import cv2
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --- Configuration Constants ---
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 30
MODEL_PATH = "emotion_model.keras"

# --- Helper Functions for Data Loading and Preprocessing ---
def load_data_and_preprocess(data_dir):
    data = []
    labels = []
    for emotion in EMOTION_LABELS:
        folder_path = os.path.join(data_dir, emotion)
        if not os.path.exists(folder_path):
            continue
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.resize(img, IMG_SIZE)
                img = img / 255.0
                data.append(img)
                labels.append(emotion)
            except:
                continue
    return np.array(data), np.array(labels)

# --- Model Definition ---
def build_transfer_model(input_shape=(48, 48, 3), num_classes=7):
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False

    inputs = Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# --- Train and Save Model ---
def train_and_save_emotion_model():
    X_train, y_train_labels = load_data_and_preprocess(TRAIN_DIR)
    X_test, y_test_labels = load_data_and_preprocess(TEST_DIR)

    if len(X_train) == 0 or len(X_test) == 0:
        return False

    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train_labels)
    y_test_encoded = encoder.transform(y_test_labels)

    y_train = to_categorical(y_train_encoded, num_classes=len(EMOTION_LABELS))
    y_test = to_categorical(y_test_encoded, num_classes=len(EMOTION_LABELS))

    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True
    )
    datagen.fit(X_train)

    model = build_transfer_model(input_shape=(48, 48, 3), num_classes=len(EMOTION_LABELS))

    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001)

    model.fit(datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
              validation_data=(X_test, y_test),
              epochs=EPOCHS,
              callbacks=[early_stopping, reduce_lr],
              verbose=1)

    model.save(MODEL_PATH)
    return True

# --- Predict Emotion ---
def predict_emotion_from_image(image_file_stream, model, face_cascade):
    if model is None or face_cascade is None:
        return "Application resources not loaded.", None

    file_bytes = np.asarray(bytearray(image_file_stream.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return "Error decoding image.", None

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_img, 1.1, 5, minSize=(30, 30))

    if len(faces) == 0:
        return "No face detected.", img

    (x, y, w, h) = faces[0]
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    roi_color = img[y:y+h, x:x+w]
    roi_resized = cv2.resize(roi_color, IMG_SIZE)
    roi_normalized = roi_resized / 255.0
    roi_input = roi_normalized.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 3)

    prediction = model.predict(roi_input, verbose=0)
    emotion_index = np.argmax(prediction)
    emotion = EMOTION_LABELS[emotion_index]
    confidence = np.max(prediction)

    return f"{emotion} ({confidence * 100:.1f}%)", img
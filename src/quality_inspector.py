import os
import glob
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

# Global flag for TensorFlow availability
HAS_TENSORFLOW = False
try:
    import tensorflow as tf
    from tensorflow.keras import layers
    HAS_TENSORFLOW = True
except (ImportError, ModuleNotFoundError):
    print("[Quality Inspector] TensorFlow not available. Using PyTorch fallback for the defect classifier.")

# Path configuration
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "casting_data", "casting_data")
TF_MODEL_PATH = os.path.join(BASE_DIR, "quality_classifier_tf.h5")
PT_MODEL_PATH = os.path.join(BASE_DIR, "quality_classifier_pt.pth")

# Initialize the PyTorch feature extractor (MobileNetV3 Small)
print("[Quality Inspector] Initializing PyTorch MobileNetV3 feature extractor...")
try:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    pytorch_encoder = models.mobilenet_v3_small(weights=weights)
    preprocess = weights.transforms()
except AttributeError:
    pytorch_encoder = models.mobilenet_v3_small(pretrained=True)
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

pytorch_encoder.eval()

# Fallback PyTorch Classifier Model definition
class PyTorchDefectClassifier(nn.Module):
    def __init__(self):
        super(PyTorchDefectClassifier, self).__init__()
        self.fc1 = nn.Linear(1000, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def extract_features_pytorch(image_path):
    """Loads an image and uses the PyTorch MobileNetV3 to extract a 1000-dimensional feature vector."""
    try:
        img = Image.open(image_path).convert("RGB")
        img_t = preprocess(img).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            features = pytorch_encoder(img_t)
            
        return features.squeeze(0).numpy()  # Return as 1D numpy array
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

def train_quality_classifier(max_samples_per_class=150):
    """
    Extracts PyTorch image features for a subset of the casting dataset 
    and trains a TensorFlow Keras model (or PyTorch fallback) to classify defects.
    """
    train_dir = os.path.join(DATA_DIR, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Missing casting_data training directory at {train_dir}")
        
    ok_images = glob.glob(os.path.join(train_dir, "ok_front", "*.jpeg")) + glob.glob(os.path.join(train_dir, "ok_front", "*.jpg"))
    def_images = glob.glob(os.path.join(train_dir, "def_front", "*.jpeg")) + glob.glob(os.path.join(train_dir, "def_front", "*.jpg"))
    
    # Shuffle and limit dataset sizes for quick training
    np.random.shuffle(ok_images)
    np.random.shuffle(def_images)
    ok_images = ok_images[:max_samples_per_class]
    def_images = def_images[:max_samples_per_class]
    
    print(f"[Quality Inspector] Found {len(ok_images)} normal and {len(def_images)} defective images for training.")
    
    X_list = []
    y_list = []
    
    # Extract features using PyTorch
    print("[Quality Inspector] Extracting image features using PyTorch...")
    for img_path in ok_images:
        feat = extract_features_pytorch(img_path)
        if feat is not None:
            X_list.append(feat)
            y_list.append(0)  # Class 0: Normal (OK)
            
    for img_path in def_images:
        feat = extract_features_pytorch(img_path)
        if feat is not None:
            X_list.append(feat)
            y_list.append(1)  # Class 1: Defective (DEF)
            
    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"[Quality Inspector] Completed feature extraction. Feature matrix shape: {X.shape}")
    
    if HAS_TENSORFLOW:
        print("[Quality Inspector] Training TensorFlow classifier...")
        tf_classifier = tf.keras.Sequential([
            layers.Input(shape=(1000,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(2, activation="softmax")
        ])
        
        tf_classifier.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        tf_classifier.fit(X, y, epochs=15, batch_size=16, validation_split=0.2, verbose=1)
        tf_classifier.save(TF_MODEL_PATH)
        print(f"[Quality Inspector] Saved trained TensorFlow model to {TF_MODEL_PATH}")
    else:
        print("[Quality Inspector] Training PyTorch fallback classifier...")
        # Train PyTorch model
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        model = PyTorchDefectClassifier()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for epoch in range(15):
            optimizer.zero_grad()
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
            
            # Simple accuracy calculation
            _, predicted = torch.max(outputs.data, 1)
            accuracy = (predicted == y_tensor).sum().item() / len(y_tensor)
            print(f"Epoch {epoch+1}/15 - Loss: {loss.item():.4f} - Accuracy: {accuracy:.4f}")
            
        torch.save(model.state_dict(), PT_MODEL_PATH)
        print(f"[Quality Inspector] Saved trained PyTorch classifier to {PT_MODEL_PATH}")

def inspect_image(image_path):
    """
    Performs end-to-end quality inspection on a test image:
    1. Extract visual embedding via PyTorch.
    2. Classify embedding via TensorFlow (or PyTorch fallback).
    """
    features = extract_features_pytorch(image_path)
    if features is None:
        return "Error", 0.0
        
    class_labels = {0: "Normal", 1: "Defective"}
    
    if HAS_TENSORFLOW and os.path.exists(TF_MODEL_PATH):
        tf_classifier = tf.keras.models.load_model(TF_MODEL_PATH)
        features_input = np.expand_dims(features, axis=0)
        predictions = tf_classifier.predict(features_input, verbose=0)[0]
        class_idx = np.argmax(predictions)
        confidence = float(predictions[class_idx])
    elif os.path.exists(PT_MODEL_PATH):
        model = PyTorchDefectClassifier()
        model.load_state_dict(torch.load(PT_MODEL_PATH))
        model.eval()
        
        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            outputs = model(features_tensor)
            probabilities = torch.softmax(outputs, dim=-1).numpy()[0]
            
        class_idx = np.argmax(probabilities)
        confidence = float(probabilities[class_idx])
    else:
        raise FileNotFoundError("Trained quality classifier models not found. Please run training first.")
        
    return class_labels[class_idx], confidence

if __name__ == "__main__":
    train_quality_classifier(max_samples_per_class=50)

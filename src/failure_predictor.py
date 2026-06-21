import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score
from src.data_processor import get_training_features

MODEL_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "failure_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "failure_scaler.pkl")

def train_failure_model():
    """Trains a Scikit-Learn RandomForestClassifier to predict machinery failure."""
    print("[Model Training] Loading engineered features from SQL...")
    X, y, feature_cols = get_training_features()
    
    # Split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardize numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest Classifier with balanced class weights to address data imbalance
    print("[Model Training] Fitting Random Forest model (handling class imbalance)...")
    clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_train_scaled, y_train)
    
    # Make predictions and evaluate
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    print(f"[Model Training] Model accuracy: {acc:.4f} | Recall: {rec:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model and the scaler to disk
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
        
    print(f"[Model Training] Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}.")

def load_predictor():
    """Loads the trained model and scaler from files."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Trained failure models not found. Please run training first.")
        
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
        
    return model, scaler

if __name__ == "__main__":
    train_failure_model()

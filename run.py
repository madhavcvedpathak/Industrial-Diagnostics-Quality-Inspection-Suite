import os
import sys

# Ensure the root folder is on the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.database import initialize_database
from src.failure_predictor import train_failure_model, MODEL_PATH
from src.quality_inspector import train_quality_classifier, TF_MODEL_PATH, PT_MODEL_PATH, HAS_TENSORFLOW

def main():
    print("==================================================================")
    print("        INDUSTRIAL MACHINERY DIAGNOSTICS & QC SUITE BOOTSTRAP     ")
    print("==================================================================")
    
    # 1. Initialize SQLite database and ingest raw logs
    print("\n[Step 1] Initializing SQLite database schema and ingesting raw logs...")
    initialize_database()
    
    # 2. Check and Train Scikit-Learn Predictive Model
    print("\n[Step 2] Checking predictive maintenance models...")
    if not os.path.exists(MODEL_PATH):
        print("Failure model not found. Training Scikit-Learn Random Forest Classifier...")
        train_failure_model()
    else:
        print("Failure model already trained. Skipping training.")
        
    # 3. Check and Train TensorFlow / PyTorch Fallback Quality Classifier
    print("\n[Step 3] Checking quality inspection models...")
    
    # Check model path depending on framework availability
    target_model_path = TF_MODEL_PATH if HAS_TENSORFLOW else PT_MODEL_PATH
    framework_name = "TensorFlow" if HAS_TENSORFLOW else "PyTorch (Fallback)"
    
    if not os.path.exists(target_model_path):
        print(f"Defect classification model not found. Training {framework_name} pipeline...")
        train_quality_classifier(max_samples_per_class=100)
    else:
        print(f"Defect classification model already trained using {framework_name}. Skipping training.")
        
    print("\n==================================================================")
    print("                      BOOTSTRAP PROCESS COMPLETED                 ")
    print("==================================================================")
    print("\nTo launch the Streamlit frontend dashboard, run:")
    print("  streamlit run app.py")
    print("==================================================================")

if __name__ == "__main__":
    main()

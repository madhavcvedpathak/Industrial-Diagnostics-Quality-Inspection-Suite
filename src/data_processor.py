import pandas as pd
import numpy as np
from src.database import get_connection

def load_raw_telemetry():
    """Queries the SQLite database and loads the raw telemetry table."""
    conn = get_connection()
    query = "SELECT * FROM telemetry ORDER BY udi"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def engineer_features(df):
    """
    Applies Pandas and NumPy operations to create physical and temporal window features:
    - Temperature Difference (Process Temp - Air Temp)
    - Rotational Power (Torque * Rotational Speed)
    - Rolling window statistics (means and standard deviations)
    """
    # Create copy to avoid mutating the original dataframe
    data = df.copy()
    
    # 1. Physical feature engineering using NumPy/Pandas
    data["temp_diff"] = data["process_temp"] - data["air_temp"]
    # Power (W) is proportional to Torque (Nm) * Rotational Speed (rpm)
    # Power = Torque * (Speed * 2 * pi / 60)
    data["power"] = data["torque"] * data["rotational_speed"] * (2 * np.pi / 60.0)
    
    # 2. Time-series rolling window features (simulate sensor history over the last 10 ticks)
    window_size = 10
    data["rolling_air_temp_mean"] = data["air_temp"].rolling(window=window_size, min_periods=1).mean()
    data["rolling_process_temp_mean"] = data["process_temp"].rolling(window=window_size, min_periods=1).mean()
    data["rolling_speed_std"] = data["rotational_speed"].rolling(window=window_size, min_periods=1).std().fillna(0)
    data["rolling_torque_mean"] = data["torque"].rolling(window=window_size, min_periods=1).mean()
    
    # Convert 'type' categorical feature (L, M, H quality variants) into numeric encodings
    type_mapping = {"L": 0, "M": 1, "H": 2}
    data["type_code"] = data["type"].map(type_mapping)
    
    return data

def get_training_features():
    """Retrieves fully engineered feature matrices and labels for model training."""
    raw_df = load_raw_telemetry()
    engineered_df = engineer_features(raw_df)
    
    # Define features and label columns
    feature_cols = [
        "type_code", "air_temp", "process_temp", "rotational_speed", 
        "torque", "tool_wear", "temp_diff", "power", 
        "rolling_air_temp_mean", "rolling_process_temp_mean", 
        "rolling_speed_std", "rolling_torque_mean"
    ]
    
    X = engineered_df[feature_cols]
    y = engineered_df["target"]
    
    return X, y, feature_cols

if __name__ == "__main__":
    df = load_raw_telemetry()
    features = engineer_features(df)
    print(f"[Processor] Engineered dataset shape: {features.shape}")
    print(features[["udi", "temp_diff", "power", "rolling_speed_std"]].head())

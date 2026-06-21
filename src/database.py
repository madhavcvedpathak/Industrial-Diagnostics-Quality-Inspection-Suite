import sqlite3
import os
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "machinery_diagnostics.db")
CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "predictive_maintenance.csv")

def get_connection():
    """Establish a connection to the persistent SQLite database."""
    return sqlite3.connect(DB_PATH)

def initialize_database():
    """Create tables and ingest the raw CSV dataset into SQLite."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Create table for physical telemetry logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS telemetry (
            udi INTEGER PRIMARY KEY,
            product_id TEXT,
            type TEXT,
            air_temp REAL,
            process_temp REAL,
            rotational_speed REAL,
            torque REAL,
            tool_wear REAL,
            target INTEGER,
            failure_type TEXT
        )
    """)
    
    # 2. Create table for visual part quality inspection logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inspection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            predicted_class TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    
    # Ingest CSV into SQLite if the table is empty
    cursor.execute("SELECT COUNT(*) FROM telemetry")
    count = cursor.fetchone()[0]
    
    if count == 0:
        print(f"[Database] Ingesting raw CSV data into telemetry table...")
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"Missing predictive_maintenance.csv at {CSV_PATH}. Please download it from Kaggle.")
        
        # Load CSV using Pandas
        df = pd.read_csv(CSV_PATH)
        
        # Rename columns to match SQLite schema
        df.columns = [
            "udi", "product_id", "type", "air_temp", "process_temp",
            "rotational_speed", "torque", "tool_wear", "target", "failure_type"
        ]
        
        # Write to SQLite
        df.to_sql("telemetry", conn, if_exists="append", index=False)
        print(f"[Database] Ingested {len(df)} rows into telemetry table.")
    else:
        print(f"[Database] Telemetry table already contains {count} records. Skipping ingestion.")
        
    conn.close()

if __name__ == "__main__":
    initialize_database()

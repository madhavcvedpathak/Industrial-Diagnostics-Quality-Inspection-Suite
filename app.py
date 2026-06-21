import os
import glob
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from src.database import get_connection
from src.data_processor import engineer_features
from src.failure_predictor import load_predictor
from src.quality_inspector import inspect_image

# Page Settings & Theme Enforcement
st.set_page_config(
    page_title="Industrial Analytics and Quality Inspection Suite",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b;
    }
    
    h1, h2, h3, h4 {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }
    
    div[data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 16px;
    }
    
    .stButton>button {
        background-color: #3b82f6 !important;
        color: #ffffff !important;
        border: 1px solid #2563eb !important;
        padding: 8px 24px !important;
        border-radius: 4px !important;
        font-weight: 500 !important;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #2563eb !important;
        border-color: #1d4ed8 !important;
    }
</style>
""", unsafe_allow_html=True)

# Custom HTML Metric Card Helper
def render_metric_card(title, value, status="info"):
    color_map = {
        "success": {"border": "#10b981", "text": "#10b981"},
        "danger": {"border": "#ef4444", "text": "#f87171"},
        "warning": {"border": "#f59e0b", "text": "#fbbf24"},
        "info": {"border": "#3b82f6", "text": "#60a5fa"}
    }
    c = color_map[status]
    return f"""
    <div style="background-color: #1e293b; border-left: 4px solid {c['border']}; border-top: 1px solid #334155; border-right: 1px solid #334155; border-bottom: 1px solid #334155; padding: 16px; border-radius: 6px; margin: 8px 0; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);">
        <span style="font-size: 11px; font-weight: 600; color: #94a3b8; display: block; letter-spacing: 0.05em; text-transform: uppercase;">{title}</span>
        <span style="font-size: 20px; font-weight: 700; color: {c['text']}; display: block; margin-top: 4px;">{value}</span>
    </div>
    """

# Load models
@st.cache_resource
def get_models():
    try:
        model, scaler = load_predictor()
        return model, scaler
    except Exception as e:
        return None, None

model, scaler = get_models()

# Sidebar Navigation Header
st.sidebar.markdown("<h3 style='text-align: center; margin-bottom: 24px; color: #3b82f6 !important; font-weight: 600;'>Operations Portal</h3>", unsafe_allow_html=True)
app_mode = st.sidebar.selectbox(
    "Select Analysis Module",
    ["System Overview", "Telemetry Diagnostics", "Quality Control Hub"]
)

# ==========================================
# MODULE 1: SYSTEM OVERVIEW
# ==========================================
if app_mode == "System Overview":
    st.markdown("<h1 style='color: #3b82f6 !important; margin-bottom: 0px;'>System Overview</h1>", unsafe_allow_html=True)
    st.markdown("Global analytics and fleet performance metrics aggregated from database operations.")
    st.markdown("---")
    
    # Query database records
    conn = get_connection()
    df_raw = pd.read_sql_query("SELECT * FROM telemetry", conn)
    logs_df = pd.read_sql_query("SELECT * FROM inspection_logs", conn)
    conn.close()
    
    total_machines = df_raw["product_id"].nunique()
    failed_records = df_raw[df_raw["target"] == 1].shape[0]
    failure_rate = (failed_records / df_raw.shape[0]) * 100
    total_inspections = logs_df.shape[0]
    
    # Overview metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("Total Active Machines", f"{total_machines} Units", "info"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("Historical Failure Rate", f"{failure_rate:.2f}%", "warning" if failure_rate > 2.0 else "success"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("Quality Audits Executed", f"{total_inspections} Audits", "info"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("Operational Database Logs", f"{df_raw.shape[0]} Records", "success"), unsafe_allow_html=True)
        
    st.markdown("### Fleet Distribution Analytics")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.write("Distribution of Failure Types in Fleet")
        failure_counts = df_raw[df_raw["failure_type"] != "No Failure"]["failure_type"].value_counts()
        if not failure_counts.empty:
            st.bar_chart(failure_counts)
        else:
            st.info("No recorded failures in the fleet database.")
            
    with col_chart2:
        st.write("Active Machine Tiers (H: High, M: Medium, L: Low Quality)")
        tier_counts = df_raw["type"].value_counts()
        st.bar_chart(tier_counts)
        
    st.markdown("### Fleet Registry & Health Ledger")
    # Generate summary list of machines and their last state
    summary_list = []
    for pid in df_raw["product_id"].unique()[:15]: # Show top 15 for brevity
        m_data = df_raw[df_raw["product_id"] == pid].copy()
        eng_data = engineer_features(m_data)
        feature_cols = [
            "type_code", "air_temp", "process_temp", "rotational_speed", 
            "torque", "tool_wear", "temp_diff", "power", 
            "rolling_air_temp_mean", "rolling_process_temp_mean", 
            "rolling_speed_std", "rolling_torque_mean"
        ]
        X_sample = eng_data[feature_cols].tail(1)
        if model is not None and scaler is not None:
            X_scaled = scaler.transform(X_sample)
            prob = model.predict_proba(X_scaled)[0, 1]
            status = "Failure Risk" if prob > 0.5 else "Caution" if prob > 0.2 else "Healthy"
        else:
            prob = 0.0
            status = "Unknown"
        summary_list.append({
            "Machine ID": pid,
            "Quality Tier": m_data["type"].iloc[-1],
            "RPM": f"{m_data['rotational_speed'].iloc[-1]}",
            "Torque (Nm)": f"{m_data['torque'].iloc[-1]}",
            "Tool Wear (min)": f"{m_data['tool_wear'].iloc[-1]}",
            "Last Logged Failure Mode": m_data["failure_type"].iloc[-1],
            "Current Risk Score": f"{prob * 100:.1f}%",
            "Diagnostics Status": status
        })
        
    summary_df = pd.DataFrame(summary_list)
    
    # Custom colored cell highlighting using Streamlit dataframe style
    def color_status(val):
        color = '#10b981' if val == 'Healthy' else '#f59e0b' if val == 'Caution' else '#ef4444' if val == 'Failure Risk' else '#e2e8f0'
        return f'color: {color}; font-weight: 600;'
        
    st.dataframe(summary_df.style.map(color_status, subset=["Diagnostics Status"]), use_container_width=True)

# ==========================================
# MODULE 2: TELEMETRY DIAGNOSTICS
# ==========================================
elif app_mode == "Telemetry Diagnostics":
    st.markdown("<h1 style='color: #3b82f6 !important; margin-bottom: 0px;'>Telemetry Diagnostics</h1>", unsafe_allow_html=True)
    st.markdown("Detailed diagnostics and simulation panel for individual machinery units.")
    st.markdown("---")
    
    # Select View mode
    diag_mode = st.radio("Choose Analysis Mode", ["Single Machine Diagnostic Logs", "Interactive Failure Simulator Sandbox"], horizontal=True)
    
    conn = get_connection()
    df_raw = pd.read_sql_query("SELECT * FROM telemetry", conn)
    conn.close()
    
    if diag_mode == "Single Machine Diagnostic Logs":
        unique_ids = df_raw["product_id"].unique()
        selected_id = st.selectbox("Select Active Machine ID", unique_ids)
        
        machine_data = df_raw[df_raw["product_id"] == selected_id].copy()
        engineered_data = engineer_features(machine_data)
        
        feature_cols = [
            "type_code", "air_temp", "process_temp", "rotational_speed", 
            "torque", "tool_wear", "temp_diff", "power", 
            "rolling_air_temp_mean", "rolling_process_temp_mean", 
            "rolling_speed_std", "rolling_torque_mean"
        ]
        
        X_sample = engineered_data[feature_cols]
        
        if model is not None and scaler is not None:
            X_sample_scaled = scaler.transform(X_sample)
            probabilities = model.predict_proba(X_sample_scaled)[:, 1]
            latest_prob = probabilities[-1]
            
            # Determine Status
            if latest_prob > 0.5:
                status_text, status_type = "Failure Alert", "danger"
            elif latest_prob > 0.2:
                status_text, status_type = "Caution", "warning"
            else:
                status_text, status_type = "Operational", "success"
                
            st.markdown("<h3 style='margin-top: 16px; font-size: 18px;'>Live Operational Health Indicators</h3>", unsafe_allow_html=True)
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            with metric_col1:
                st.markdown(render_metric_card("Operational Status", status_text, status_type), unsafe_allow_html=True)
            with metric_col2:
                st.markdown(render_metric_card("Failure Risk Probability", f"{latest_prob * 100:.2f}%", status_type), unsafe_allow_html=True)
            with metric_col3:
                st.markdown(render_metric_card("Spindle Speed", f"{machine_data['rotational_speed'].iloc[-1]:.0f} RPM", "info"), unsafe_allow_html=True)
            with metric_col4:
                st.markdown(render_metric_card("Active Tool Wear", f"{machine_data['tool_wear'].iloc[-1]} min", "info"), unsafe_allow_html=True)
            
            st.markdown("<h3 style='margin-top: 32px; font-size: 18px;'>Time-Series Telemetry Analysis</h3>", unsafe_allow_html=True)
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.write("Temperature Profile (Air vs Process)")
                temp_plot_df = machine_data[["air_temp", "process_temp"]].copy()
                temp_plot_df.columns = ["Ambient Temp (K)", "Process Temp (K)"]
                st.area_chart(temp_plot_df)
            with chart_col2:
                st.write("Spindle Load Analysis (Speed vs Torque)")
                load_plot_df = machine_data[["rotational_speed", "torque"]].copy()
                load_plot_df.columns = ["Speed (RPM)", "Torque (Nm)"]
                st.line_chart(load_plot_df)
                
            st.markdown("<h3 style='margin-top: 32px; font-size: 18px;'>Raw Database Sensor Logs (Historical)</h3>", unsafe_allow_html=True)
            display_df = machine_data[["udi", "type", "air_temp", "process_temp", "rotational_speed", "torque", "tool_wear", "failure_type"]].copy()
            display_df.columns = ["Log Index", "Tier", "Ambient Temp (K)", "Process Temp (K)", "Speed (RPM)", "Torque (Nm)", "Wear (min)", "Status Label"]
            st.dataframe(display_df.style.format({"Ambient Temp (K)": "{:.1f}", "Process Temp (K)": "{:.1f}", "Torque (Nm)": "{:.1f}"}), use_container_width=True)
        else:
            st.error("Predictive models are missing. Run python run.py to train models.")
            
    elif diag_mode == "Interactive Failure Simulator Sandbox":
        st.markdown("<h3 style='font-size: 18px;'>Failure Simulator Sandbox</h3>", unsafe_allow_html=True)
        st.write("Adjust the sliders to simulate live engine sensor telemetry values and see how the trained model dynamically calculates the failure risk probability.")
        
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            sim_tier = st.selectbox("Product Quality Tier", ["Low Quality (L)", "Medium Quality (M)", "High Quality (H)"])
            sim_air = st.slider("Ambient Temperature (K)", 290.0, 315.0, 298.0, 0.1)
            sim_proc = st.slider("Process Temperature (K)", 300.0, 325.0, 308.0, 0.1)
            
        with col_s2:
            sim_speed = st.slider("Rotational Speed (RPM)", 1000, 3000, 1500, 10)
            sim_torque = st.slider("Motor Torque Output (Nm)", 5.0, 80.0, 40.0, 0.5)
            sim_wear = st.slider("Tool Wear (min)", 0, 250, 0, 1)
            
        # Feature Engineering calculations
        tier_mapping = {"Low Quality (L)": 0, "Medium Quality (M)": 1, "High Quality (H)": 2}
        type_code = tier_mapping[sim_tier]
        temp_diff = sim_proc - sim_air
        power = sim_torque * sim_speed * (2 * np.pi / 60.0)
        
        # In a real environment, rolling calculations rely on historic data. 
        # We fill rolling means with the current state as the baseline.
        input_data = pd.DataFrame([{
            "type_code": type_code,
            "air_temp": sim_air,
            "process_temp": sim_proc,
            "rotational_speed": sim_speed,
            "torque": sim_torque,
            "tool_wear": sim_wear,
            "temp_diff": temp_diff,
            "power": power,
            "rolling_air_temp_mean": sim_air,
            "rolling_process_temp_mean": sim_proc,
            "rolling_speed_std": 0.0,
            "rolling_torque_mean": sim_torque
        }])
        
        if model is not None and scaler is not None:
            input_scaled = scaler.transform(input_data)
            sim_prob = model.predict_proba(input_scaled)[0, 1]
            
            # Display results
            st.markdown("---")
            st.markdown("### Simulated Risk Output")
            
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                if sim_prob > 0.5:
                    st.markdown(render_metric_card("Simulated Status", "CRITICAL RISK DETECTED", "danger"), unsafe_allow_html=True)
                elif sim_prob > 0.2:
                    st.markdown(render_metric_card("Simulated Status", "CAUTION / STRESS DETECTED", "warning"), unsafe_allow_html=True)
                else:
                    st.markdown(render_metric_card("Simulated Status", "NORMAL OPERATIONAL LIMITS", "success"), unsafe_allow_html=True)
            with col_res2:
                st.markdown(render_metric_card("Calculated Failure Probability", f"{sim_prob * 100:.2f}%", "danger" if sim_prob > 0.5 else "info"), unsafe_allow_html=True)
                
            # Render a warnings display based on sensor combination rules
            if sim_speed > 2500 and sim_torque > 60:
                st.warning("Warning: Running high speeds and high torque simultaneously increases power consumption drastically, accelerating component wear.")
            if temp_diff > 12:
                st.warning("Warning: A temperature gradient (Process - Ambient) greater than 12K indicates poor heat dissipation.")
        else:
            st.error("Predictive models are missing. Run python run.py to train models.")

# ==========================================
# MODULE 3: QUALITY CONTROL HUB
# ==========================================
elif app_mode == "Quality Control Hub":
    st.markdown("<h1 style='color: #3b82f6 !important; margin-bottom: 0px;'>Quality Control Hub</h1>", unsafe_allow_html=True)
    st.markdown("Optical parts audit module classifying defect occurrences on cast metal components.")
    st.markdown("---")
    
    # Sub-navigation for QC hub
    qc_mode = st.radio("QC Sub-Portal Navigation", ["Casting Inspection Terminal", "Audit Analytics & Historical Logs"], horizontal=True)
    
    test_dir = os.path.join(os.path.dirname(__file__), "casting_data", "casting_data", "test")
    
    if qc_mode == "Casting Inspection Terminal":
        col_input1, col_input2 = st.columns(2)
        selected_img_path = None
        
        with col_input1:
            st.markdown("### Sample Catalog Items")
            if os.path.exists(test_dir):
                ok_samples = glob.glob(os.path.join(test_dir, "ok_front", "*.jpeg")) + glob.glob(os.path.join(test_dir, "ok_front", "*.jpg"))
                def_samples = glob.glob(os.path.join(test_dir, "def_front", "*.jpeg")) + glob.glob(os.path.join(test_dir, "def_front", "*.jpg"))
                
                sample_options = {}
                for i, p in enumerate(ok_samples[:5]):
                    sample_options[f"Normal Part - Sample {i+1}"] = p
                for i, p in enumerate(def_samples[:5]):
                    sample_options[f"Defective Part - Sample {i+1}"] = p
                    
                choice = st.selectbox("Select Catalog Image", ["None"] + list(sample_options.keys()))
                if choice != "None":
                    selected_img_path = sample_options[choice]
            else:
                st.warning("Casting test dataset folder structure not detected.")
                
        with col_input2:
            st.markdown("### Upload Inspection Image")
            uploaded_file = st.file_uploader("Upload Image File (.jpg, .jpeg)", type=["jpg", "jpeg"])
            if uploaded_file is not None:
                temp_path = os.path.join(os.path.dirname(__file__), "temp_uploaded.jpg")
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                selected_img_path = temp_path
                
        if selected_img_path is not None:
            st.markdown("---")
            col_view1, col_view2 = st.columns(2)
            
            with col_view1:
                st.markdown("### Physical Component Scan")
                image = Image.open(selected_img_path)
                st.image(image, caption="Component Scanner Frame", use_container_width=True)
                
            with col_view2:
                st.markdown("### Quality Audit Diagnostics")
                if st.button("Execute Structural Audit"):
                    with st.spinner("Analyzing structural properties..."):
                        result_class, confidence = inspect_image(selected_img_path)
                        
                        # Log result back to SQL
                        conn = get_connection()
                        cursor = conn.cursor()
                        cursor.execute(
                            "INSERT INTO inspection_logs (image_name, predicted_class, confidence) VALUES (?, ?, ?)",
                            (os.path.basename(selected_img_path), result_class, confidence)
                        )
                        conn.commit()
                        conn.close()
                        
                        # Render outputs with styled custom cards
                        if result_class == "Normal":
                            st.markdown(render_metric_card("Audit Result", "COMPONENT OPERATIONAL", "success"), unsafe_allow_html=True)
                        else:
                            st.markdown(render_metric_card("Audit Result", "DEFECT DETECTED", "danger"), unsafe_allow_html=True)
                            
                        st.markdown(render_metric_card("Audit Confidence Score", f"{confidence * 100:.2f}%", "info"), unsafe_allow_html=True)
                        st.success("System verified. Records logged in audit database.")
                        
    elif qc_mode == "Audit Analytics & Historical Logs":
        st.markdown("### Audit Metrics Dashboard")
        
        conn = get_connection()
        logs_df = pd.read_sql_query("SELECT * FROM inspection_logs", conn)
        conn.close()
        
        if not logs_df.empty:
            col_q1, col_q2, col_q3 = st.columns(3)
            with col_q1:
                total_audits = logs_df.shape[0]
                st.markdown(render_metric_card("Total Audited Parts", f"{total_audits} Items", "info"), unsafe_allow_html=True)
            with col_q2:
                defect_audits = logs_df[logs_df["predicted_class"] == "Defective"].shape[0]
                defect_pct = (defect_audits / total_audits) * 100
                st.markdown(render_metric_card("Defect Rate (Audit Session)", f"{defect_pct:.2f}%", "danger" if defect_pct > 5 else "success"), unsafe_allow_html=True)
            with col_q3:
                avg_conf = logs_df["confidence"].mean() * 100
                st.markdown(render_metric_card("Mean Classifier Confidence", f"{avg_conf:.2f}%", "success"), unsafe_allow_html=True)
                
            st.markdown("### Historical Audit Records")
            display_logs = logs_df[["id", "image_name", "predicted_class", "confidence", "timestamp"]].copy()
            display_logs.columns = ["Audit ID", "Image Reference", "Status Prediction", "Classification Score", "Timestamp"]
            st.dataframe(display_logs.style.format({"Classification Score": "{:.4f}"}), use_container_width=True)
        else:
            st.info("No quality control audits logged in database yet. Run an inspection on the terminal tab first.")

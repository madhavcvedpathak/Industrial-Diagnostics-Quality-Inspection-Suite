<div align="center">
  <h1 align="center">🏭 Industrial Analytics & Quality Inspection Suite</h1>
  <h3>An AI-powered dashboard for predictive maintenance and automated quality control</h3>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/ML-Scikit--Learn-orange.svg" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/DB-SQLite-003B57.svg" alt="SQLite">
</p>

## 📖 Overview

The **Industrial Analytics & Quality Inspection Suite** is a comprehensive, production-ready platform designed to bring machine learning into the manufacturing space. It solves two critical industrial challenges:
1. **Predictive Maintenance:** Analyzing real-time telemetry (RPM, torque, temperatures, tool wear) to predict machine failures *before* they happen.
2. **Quality Control:** Using computer vision to automatically inspect cast metal components and flag structural defects on the assembly line.

Built with an elegant, responsive UI using Streamlit, this suite acts as a centralized "Operations Portal" for engineers and quality assurance teams.

---

## ✨ Key Features

- **📊 Global System Overview:** A high-level dashboard showing active machine counts, historical failure rates, and quality audit logs aggregated from an operational database.
- **⚙️ Telemetry Diagnostics:**
  - View live operational health indicators and failure risk probabilities for individual machines.
  - Interactive "Failure Simulator Sandbox" to tweak sensor values (Ambient Temp, Spindle Speed, Torque) and observe real-time risk calculations.
- **🔍 Quality Control Hub:** 
  - An optical parts audit module that analyzes images of cast metal components.
  - Accurately classifies parts as "Normal" or "Defective" with a confidence score.
  - Automatically logs all inspections to a historical database for compliance and tracking.

---

## 🛠️ Architecture & Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/) with custom injected CSS for a premium dark-mode aesthetic.
- **Data Engineering:** `pandas` and `numpy` for real-time feature engineering (e.g., rolling means, temp differentials, power calculation).
- **Machine Learning (Predictive Maintenance):** Custom trained classification models using `scikit-learn` to calculate risk probabilities.
- **Computer Vision (Quality Control):** Image processing using `PIL` and deep learning methodologies.
- **Database:** `SQLite` (via `src.database`) for persistent storage of telemetry and inspection logs.

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed. 

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_GITHUB_USERNAME/Industrial-Diagnostics-Quality-Inspection-Suite.git
   cd Industrial-Diagnostics-Quality-Inspection-Suite
   ```

2. **Run the setup script (Windows):**
   ```bash
   ./setup_env.ps1
   # Or using the batch script: setup_env.bat
   ```
   *Note: This will create a virtual environment and install dependencies.*

3. **Manual Setup (Alternative):**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   # source venv/bin/activate    # Linux/Mac
   pip install -r requirements.txt
   ```

### Running the Application

1. **Train the ML Models (Required on first run):**
   ```bash
   python run.py
   ```
2. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## 📸 Screenshots

*(To make this profile even more outstanding, add a screenshot of the Streamlit dashboard running here!)*

---

<div align="center">
  <b>Built with ❤️ by Madhav C. Vedpathak</b>
</div>

Patient Vital Monitoring & Alert System
A machine learning–powered healthcare monitoring system that analyzes patient vital signs such as heart rate, blood pressure, temperature, SpO₂, and respiratory rate to predict whether a patient is stable or critical. The system includes an alert module and API endpoints for real-time health assessments.

⭐ Features

Real-Time Health Status Prediction

Alert System for Critical Vitals

ML Model Integration (Pickle-based)

API Endpoint for Prediction

CSV-based Batch Prediction

Modular & Scalable Code Structure

Sample Dataset Included

🧠 Tech Stack

Programming Language: Python

Frameworks: FastAPI / Flask (based on your app.py)

Machine Learning: Scikit-learn

Data Handling: Pandas, NumPy

Model Storage: Pickle (vitals_model.pkl)

🚀 Getting Started
Prerequisites

Python 3.10 or higher

Pip package manager

Virtual environment (optional but recommended)

📦 Installation
1. Clone the Repository
git clone <your-repo-link>
cd patient-vital-monitoring

2. Install Dependencies
pip install -r requirements.txt

3. Activate Virtual Environment (Optional)
venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux

⚙ Environment Setup

No special configuration required.
Ensure these files exist:

vitals_model.pkl

sample_patient_data.csv

▶ Running the Application
Start the Backend Server:
python app.py

Test ML Predictions:
python model.py

Trigger Alert Logic:
python alert.py

📁 Project Structure
patient-vital-monitoring/
├── app.py                  # Backend API server
├── model.py                # ML prediction logic
├── alert.py                # Alert module
├── vitals_model.pkl        # Trained ML model
├── sample_patient_data.csv # Sample dataset
├── requirements.txt        # Dependencies
└── __pycache__/            # Cache files

@echo off
echo ==============================================================================
echo Launching SSA 8-Crop Precision Agriculture Yield Prediction Dashboard
echo Researcher: Mohamed Abdulaziz Mohamed (ID: 670006) ^| Supervisor: Dr. Gabriel Otieno
echo ==============================================================================
".venv\Scripts\python.exe" -m streamlit run dashboard_app.py --server.port 8501
pause

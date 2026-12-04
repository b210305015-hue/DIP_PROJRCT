@echo off
cd /d "%~dp0"
echo Starting Brain MRI Dashboard...
python -m streamlit run app.py --server.port 8501
pause
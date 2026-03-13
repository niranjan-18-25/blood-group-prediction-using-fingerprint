@echo off
title HemaTrace — Blood Group Prediction Server
color 0A
echo.
echo  =========================================
echo   HemaTrace — Blood Group Prediction API
echo  =========================================
echo.
echo  [1/3] Copying project files...
copy /Y "%~dp0main.py"                    "C:\Users\Admin\Documents\bloodprint-ai\main.py" >nul
copy /Y "%~dp0bloodprint-prediction.html" "C:\Users\Admin\Documents\bloodprint-ai\bloodprint-prediction.html" >nul
echo  Files copied

echo  [2/3] Checking dependencies...
pip show fastapi >nul 2>&1 || pip install fastapi "uvicorn[standard]" python-multipart tensorflow opencv-python numpy pillow
echo  Dependencies OK

echo  [3/3] Starting server (TFLite mode)...
echo.
echo  =========================================
echo   Open browser: http://localhost:8000
echo   Model: blood_group_model.tflite
echo   Press Ctrl+C to stop
echo  =========================================
echo.
cd /d "C:\Users\Admin\Documents\bloodprint-ai"
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
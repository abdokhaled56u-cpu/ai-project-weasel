@echo off
cd /d "%~dp0"
echo Starting Smart Transit ML Dashboard...
echo Keep this black window open while using the app in your browser!
"C:\Users\AAA\anaconda3\python.exe" -m streamlit run app.py --browser.gatherUsageStats=false
pause

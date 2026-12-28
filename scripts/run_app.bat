@echo off
REM Wrapper script to run Streamlit app with correct environment variables

REM Set protobuf environment variable
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

REM Launch Streamlit app from parent directory
echo Starting Enhanced TD-BERT Demo App...
echo.
echo The app will open in your default browser.
echo Press Ctrl+C to stop the server.
echo.

cd /d "%~dp0.."
streamlit run app.py

pause

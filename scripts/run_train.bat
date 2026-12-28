@echo off
REM Wrapper script to set environment variables and run training
REM This fixes protobuf compatibility issues

set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
set TF_CPP_MIN_LOG_LEVEL=3

echo ================================================================
echo Enhanced TD-BERT Training Wrapper
echo ================================================================
echo.
echo Environment configured:
echo   - PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
echo   - TF_CPP_MIN_LOG_LEVEL=3
echo.

REM Run from parent directory
cd /d "%~dp0.."
python -m src.run train %*


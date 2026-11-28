@echo off
rem Usage: generate.bat image1 [image2 ...] [options]
if "%~1"=="" (
    echo Usage: generate.bat ^<image1^> [image2 ...] [--pipeline-type 1536_cascade] [--no-unity]
    exit /b 1
)
"%~dp0venv\Scripts\python.exe" "%~dp0generate.py" %*

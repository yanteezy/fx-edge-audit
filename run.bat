@echo off
rem Runs a script with the project venv: run.bat src\market_model.py pilot
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python %*

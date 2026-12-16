@echo off
chcp 65001 >nul
title BISINDO App
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python tidak ditemukan di PATH.
    echo Install Python 3.12 dan centang "Add Python to PATH".
    pause
    exit /b 1
)

echo Memuat BISINDO App, tunggu beberapa detik...
python project_isyarat.py
if errorlevel 1 (
    echo.
    echo Aplikasi berhenti karena error. Baca pesan di atas.
    pause
)

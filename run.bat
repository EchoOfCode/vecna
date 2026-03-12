@echo off
set CONDA_ENV=E:\conda_envs\venca_3d
call conda activate %CONDA_ENV%
if %errorlevel% neq 0 (
    echo Conda environment '%CONDA_ENV%' not found or could not be activated.
    echo Please ensure you have created the environment.
    pause
    exit /b
)

echo Environment activated. Running 2D to 3D converter...
echo Usage: python main.py --input_dir input
cmd /k

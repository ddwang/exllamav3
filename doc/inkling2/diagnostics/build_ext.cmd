@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 exit /b %errorlevel%
rem Set R to the folder holding the venv and CUDA headers, and REPO to the ExLlamaV3 checkout.
if "%R%"=="" exit /b 1
set "INCLUDE=%R%\cuda-headers\include;%INCLUDE%"
set "PATH=%R%\exllama-venv\Scripts;%PATH%"
set "TORCH_EXTENSIONS_DIR=%R%\torch-extensions-rebased"
set "MAX_JOBS=12"
set "CL=/bigobj"
set "PYTHONPATH="
cd /d "%REPO%"
"%R%\exllama-venv\Scripts\python.exe" -c "import exllamav3.ext as e; print('EXT_OK', e.exllamav3_ext.__file__)"
echo EXIT=%errorlevel%

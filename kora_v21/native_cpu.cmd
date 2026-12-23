@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~1"
if not defined PYTHON set "PYTHON=python"
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
set "VSPATH="
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH (
    echo MSVC x64 tools are required for native CPU Inductor.
    exit /b 1
)
call "%VSPATH%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo
if errorlevel 1 exit /b 1
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "CUDA_VISIBLE_DEVICES=-1"
set "TORCHINDUCTOR_CACHE_DIR=%~dp0.inductor"
"%PYTHON%" -B -u "%~dp0check_v7_native.py"
exit /b %errorlevel%

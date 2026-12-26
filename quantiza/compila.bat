@echo off
setlocal
if not defined CUDA_PATH ( echo CUDA_PATH nao definido: instale o CUDA Toolkit 12.8 & exit /b 1 )
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
"%CUDA_PATH%\bin\nvcc" -O3 -std=c++17 -arch=sm_86 --use_fast_math -Xcompiler "/bigobj /O2" quant.cu -o quant.exe

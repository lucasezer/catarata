@echo off
setlocal
if not defined CUDA_PATH ( echo CUDA_PATH nao definido: instale o CUDA Toolkit 12.8 & exit /b 1 )
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
set OPC=-O3 -std=c++20 -arch=sm_86 -DDB=8 -DDR=8 -DTAMLOTE=2048 -DTWE=2 -DSEMCONTA=0 -Xcompiler "/Zc:preprocessor /bigobj"
"%CUDA_PATH%\bin\nvcc" %OPC% -DBIBLIOTECA -shared motor.cu -o catarata.dll || exit /b 1
if "%1"=="exe" "%CUDA_PATH%\bin\nvcc" %OPC% motor.cu -o catarata.exe

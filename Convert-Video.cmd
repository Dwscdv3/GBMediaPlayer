@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" goto usage
if not "%~2"=="" goto usage
python "%~dp0tools\drop.py" "%~f1"
set "result=%errorlevel%"
goto done

:usage
echo Drop one video onto Convert-Video.cmd to build a Game Boy cartridge.
echo Output is saved under bin\converted. Existing files are kept.
set "result=1"

:done
pause
exit /b %result%

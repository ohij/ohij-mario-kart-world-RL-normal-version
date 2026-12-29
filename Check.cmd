@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -u main.py check %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

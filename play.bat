@echo off
setlocal
rem Neural Chess launcher for Windows. Double-click to play.
rem The first run sets up a private Python environment in the .venv folder.
cd /d "%~dp0"
if exist ".venv\setup-done" goto run

echo First run: setting up Neural Chess.
echo This downloads about 300 MB and takes a few minutes. Later starts are quick.
echo.
set "PYCMD="
py -3.13 --version >nul 2>&1 && set "PYCMD=py -3.13"
if not defined PYCMD py -3 --version >nul 2>&1 && set "PYCMD=py -3"
if not defined PYCMD goto nopython
%PYCMD% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-play.txt || goto failed
echo done> ".venv\setup-done"

:run
echo Starting Neural Chess. Your browser will open in a moment.
echo Keep this window open while you play. Close it to stop the game.
".venv\Scripts\python.exe" -m neuralchess.server %*
pause
exit /b

:nopython
echo.
echo Python was not found. Install Python 3.13 first: see "Windows" in the user's guide.
pause
exit /b 1

:failed
echo.
echo Setup did not finish. Check your internet connection and run play.bat again.
echo If it keeps failing, see "Troubleshooting" in the user's guide.
pause
exit /b 1

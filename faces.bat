@echo off
rem Faces only - double-click to scan photos and keep just the faces.
rem From a terminal: faces.bat FOLDER-OR-FILES  takes faces from photos already scanned.
rem Options: faces.bat --help
call "%~dp0scan.bat" faces %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%

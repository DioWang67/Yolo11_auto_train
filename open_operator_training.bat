@echo off
setlocal EnableExtensions
title YOLO Operator Training Center
set "PROJECT_ROOT=%~dp0"
set "YOLO_CONFIG_DIR=%PROJECT_ROOT%data\.ultralytics"
rem Ultralytics must not pip-install into the locked env (stations are offline).
set "YOLO_AUTOINSTALL=False"
if not exist "%YOLO_CONFIG_DIR%" mkdir "%YOLO_CONFIG_DIR%"
set "CHECK_MODE=0"
set "BACKGROUND_ARG="
if /I "%~1"=="--check" set "CHECK_MODE=1"
if /I "%~2"=="--background" set "BACKGROUND_ARG=--background"
rem --label is started windowless by the inference GUI: never pause on it.
if /I "%~1"=="--label" set "BACKGROUND_ARG=--background"
cd /d "%PROJECT_ROOT%" || (
    echo ERROR: Training project directory was not found: %PROJECT_ROOT%
    if "%CHECK_MODE%"=="0" pause
    exit /b 1
)

set "PYTHON_EXE="
if defined PICTURE_TOOL_PYTHON if exist "%PICTURE_TOOL_PYTHON%" set "PYTHON_EXE=%PICTURE_TOOL_PYTHON%"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
rem The locked training env (requirements/requirements.txt, Python 3.11). The
rem older anomalib_env / yolo_anomalib envs cannot run the anomalib 2.x stack.
if not defined PYTHON_EXE if exist "D:\miniconda\envs\yolo_train_py311\python.exe" set "PYTHON_EXE=D:\miniconda\envs\yolo_train_py311\python.exe"
if not defined PYTHON_EXE (
    where python >nul 2>nul
    if not errorlevel 1 set "PYTHON_EXE=python"
)
if not defined PYTHON_EXE (
    echo ERROR: Python was not found.
    if "%CHECK_MODE%"=="0" if not defined BACKGROUND_ARG pause
    exit /b 1
)

set "PYTHONPATH=%PROJECT_ROOT%src;%PYTHONPATH%"
"%PYTHON_EXE%" -c "import picture_tool" >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python cannot import picture_tool.
    echo Python: %PYTHON_EXE%
    echo Source: %PROJECT_ROOT%src
    if "%CHECK_MODE%"=="0" if not defined BACKGROUND_ARG pause
    exit /b 1
)
"%PYTHON_EXE%" -m picture_tool.doctor --runtime-only
if errorlevel 1 (
    echo ERROR: Training runtime environment check failed.
    echo Python: %PYTHON_EXE%
    if "%CHECK_MODE%"=="0" if not defined BACKGROUND_ARG pause
    exit /b 1
)
if "%CHECK_MODE%"=="1" (
    echo Operator training launcher OK
    echo Python: %PYTHON_EXE%
    echo Source: %PROJECT_ROOT%src
    exit /b 0
)

if /I "%~1"=="--label" goto :label

if /I "%~1"=="--import" (
    if "%~2"=="" (
        echo ERROR: Missing portable training ZIP path.
        pause
        exit /b 1
    )
    "%PYTHON_EXE%" -m picture_tool.gui.app --import-package "%~2"
) else if /I "%~1"=="--open" (
    REM Open the tool with no job pre-selected. Unlike the no-argument
    REM case below, this does not require a resumable job to exist, so it
    REM still works once the latest job has already been deployed.
    "%PYTHON_EXE%" -m picture_tool.gui.app
) else if "%~1"=="" (
    "%PYTHON_EXE%" -m picture_tool.gui.app --resume-latest
) else (
    "%PYTHON_EXE%" -m picture_tool.gui.app --handoff "%~1" %BACKGROUND_ARG%
)
if errorlevel 1 (
    echo ERROR: Training center failed to start.
    if not defined BACKGROUND_ARG pause
    exit /b 1
)
exit /b 0

:label
rem Open LabelImg for the inference GUI's new-model page. The request is a
rem JSON file (images, labels, classes); see picture_tool.annotate. Outside
rem any ( ) block on purpose: there %ERRORLEVEL% is read after the module
rem runs, so the caller sees its real exit code.
if "%~2"=="" (
    echo ERROR: Missing annotation request path.
    exit /b 1
)
"%PYTHON_EXE%" -m picture_tool.annotate "%~2"
exit /b %ERRORLEVEL%

@echo off
rem Spotify AI Sorter: arranque para Windows. Haz doble clic en este archivo.
rem 1. Instala uv la primera vez (gestiona Python y las dependencias).
rem 2. Si la carpeta se descargo con git, busca actualizaciones y las aplica solo si
rem    es seguro (avance rapido). Tu configuracion (.env) y tus datos (data\) nunca
rem    se tocan: Git los ignora.
rem 3. Abre la app. Las dependencias solo se descargan la primera vez o cuando una
rem    actualizacion las cambia (uv.lock).
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Spotify AI Sorter
echo Spotify AI Sorter
echo.

rem -- 1. uv ------------------------------------------------------
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if not errorlevel 1 goto updates
echo Instalando uv (solo la primera vez)...
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul
if errorlevel 1 (
    set "MSG=No se pudo instalar uv. Comprueba tu conexión a internet y vuelve a intentarlo."
    goto fail
)

:updates
rem -- 2. Actualizaciones (solo si se descargo con git) -------------
if not exist ".git" goto run
where git >nul 2>nul
if errorlevel 1 goto run
echo Buscando actualizaciones...
set "GIT_TERMINAL_PROMPT=0"
git fetch --quiet 2>nul
if errorlevel 1 (
    echo Sin conexión con GitHub: sigo sin actualizar.
    goto run
)
git rev-parse --abbrev-ref --symbolic-full-name @{u} >nul 2>nul
if errorlevel 1 goto run
for /f %%i in ('git rev-parse HEAD') do set "LOCAL=%%i"
for /f %%i in ('git rev-parse @{u}') do set "REMOTE=%%i"
if "%LOCAL%"=="%REMOTE%" (
    echo Ya tienes la última versión.
    goto run
)
git merge-base --is-ancestor HEAD @{u}
if errorlevel 1 (
    echo Tu copia tiene cambios propios: no se actualiza automáticamente.
    goto run
)
git merge --ff-only --quiet @{u} 2>nul
if errorlevel 1 (
    echo No se pudo actualizar. Sigues con tu versión actual; tu configuración no se ha tocado.
) else (
    echo Actualizado a la última versión.
)

:run
rem -- 3. Abrir la app ---------------------------------------------
echo.
echo Abriendo la app en tu navegador... (la primera vez tarda unos minutos)
echo Para cerrarla, usa el botón "Salir y cerrar la app" de la barra lateral.
echo.
uv run --frozen spotify-sorter
if errorlevel 1 (
    set "MSG=La app se cerró con un error. Si necesitas ayuda, copia el texto de arriba."
    goto fail
)
echo.
echo App cerrada. Esta ventana se cerrará sola.
timeout /t 3 >nul
exit /b 0

:fail
echo.
echo ERROR: %MSG%
echo.
pause
exit /b 1

@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo  AquaVita - app de fotos
echo  (a primeira vez demora uns minutos: instala o TensorFlow)
echo.
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist ".venv\Scripts\python.exe" (
    echo Nao achei o Python. Instale o Python 3.12 em https://www.python.org/downloads/ marcando "Add python.exe to PATH" e rode de novo.
    pause & exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Falhou a instalacao. Veja a mensagem acima. & rmdir /s /q .venv & pause & exit /b 1)
)
rem confere se falta alguma biblioteca nova (ex.: google-genai do agente de Cultivo); rapido se ja estiver tudo instalado
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
".venv\Scripts\python.exe" app.py
pause

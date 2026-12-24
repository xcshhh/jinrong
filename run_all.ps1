$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe scripts\collect_data.py --pages 150
& .\.venv\Scripts\python.exe scripts\run_pipeline.py
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
Write-Host "Pipeline complete. Start Streamlit: .\.venv\Scripts\streamlit.exe run app\streamlit_app.py"


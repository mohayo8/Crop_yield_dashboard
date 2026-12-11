@echo off
echo ==============================================================================
echo Executing Stage-by-Stage Crop Yield ML Notebooks (01 through 06) on GPU
echo ==============================================================================
".venv\Scripts\python.exe" -c "import nbformat; from nbclient import NotebookClient; from pathlib import Path; [print(f'Running {p.name}...') or NotebookClient(nb:=nbformat.read(p, as_version=4), timeout=600, kernel_name='python3').execute() and nbformat.write(nb, p) for p in sorted(Path('.').glob('0*.ipynb'))]"
pause

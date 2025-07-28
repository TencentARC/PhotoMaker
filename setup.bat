
@echo off

python -m venv venv

call venv\Scripts\activate.bat

pip install -U pip

pip install -r requirements.txt

pip install -e .

python gradio_demo/app.py



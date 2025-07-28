#!/bin/bash
set -e
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
python gradio_demo/app.py

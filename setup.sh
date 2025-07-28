#!/bin/bash
set -e
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='TencentARC/PhotoMaker', filename='photomaker-v1.bin', repo_type='model')"
python gradio_demo/app.py

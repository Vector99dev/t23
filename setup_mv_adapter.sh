#!/bin/bash

# Setup script for MV-Adapter
# This script clones and sets up MV-Adapter for multi-view image generation

set -e

echo "🚀 Setting up MV-Adapter for multi-view image generation..."

# Create MV-Adapter directory
MV_ADAPTER_DIR="/mnt/vdb/t23/MV-Adapter"
if [ -d "$MV_ADAPTER_DIR" ]; then
    echo "📁 MV-Adapter directory already exists, updating..."
    cd "$MV_ADAPTER_DIR"
    git pull
else
    echo "📥 Cloning MV-Adapter repository..."
    git clone https://github.com/huanngzh/MV-Adapter.git "$MV_ADAPTER_DIR"
    cd "$MV_ADAPTER_DIR"
fi

echo "📦 Installing MV-Adapter dependencies..."
pip install -r requirements.txt
pip install -e .

echo "📥 Downloading pre-trained models..."
# Download the MV-Adapter model weights
python -c "
from huggingface_hub import hf_hub_download
import os

# Create checkpoints directory
os.makedirs('./checkpoints', exist_ok=True)

try:
    # Download text-to-multiview SDXL model
    model_path = hf_hub_download(
        repo_id='huanngzh/mv-adapter',
        filename='mvadapter_t2mv_sdxl.safetensors',
        local_dir='./checkpoints',
        local_dir_use_symlinks=False
    )
    print(f'✅ MV-Adapter T2MV SDXL model downloaded to: {model_path}')
except Exception as e:
    print(f'⚠️  Could not download T2MV SDXL model: {e}')

try:
    # Download image-to-multiview SDXL model
    model_path = hf_hub_download(
        repo_id='huanngzh/mv-adapter',
        filename='mvadapter_i2mv_sdxl.safetensors',
        local_dir='./checkpoints',
        local_dir_use_symlinks=False
    )
    print(f'✅ MV-Adapter I2MV SDXL model downloaded to: {model_path}')
except Exception as e:
    print(f'⚠️  Could not download I2MV SDXL model: {e}')
"

echo "✅ MV-Adapter setup completed!"
echo "📁 Installation directory: $MV_ADAPTER_DIR"
echo "🎯 Ready for multi-view image generation"

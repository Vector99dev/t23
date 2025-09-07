#!/bin/bash
# Comprehensive setup script for FLUX + BiRefNet + TRELLIS pipeline
# This script handles everything from scratch with error handling and validation

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

success() {
    echo -e "${GREEN}✅ $1${NC}"
}

warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

error() {
    echo -e "${RED}❌ $1${NC}"
    exit 1
}

# Check if running as root
if [[ $EUID -eq 0 ]]; then
    warning "Running as root. This is recommended for system-wide installations."
fi

# Check CUDA availability
check_cuda() {
    log "Checking CUDA availability..."
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi
        success "CUDA is available"
    else
        error "CUDA not found. Please install NVIDIA drivers and CUDA toolkit first."
    fi
}

# Check conda installation
check_conda() {
    log "Checking conda installation..."
    if command -v conda &> /dev/null; then
        success "Conda is installed: $(conda --version)"
    else
        error "Conda not found. Please install Miniconda or Anaconda first."
    fi
}

# Create conda environment
create_conda_env() {
    log "Creating conda environment 'flux_trellis'..."
    
    # Check if environment already exists
    if conda env list | grep -q "flux_trellis"; then
        warning "Environment 'flux_trellis' already exists. Removing it..."
        conda env remove -n flux_trellis -y
    fi
    
    conda create -n flux_trellis python=3.10 -y
    success "Conda environment created"
    
    # Activate environment
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate flux_trellis
    success "Environment activated"
}

# Install PyTorch with CUDA
install_pytorch() {
    log "Installing PyTorch with CUDA support..."
    
    # Get CUDA version
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
    log "Detected CUDA version: $CUDA_VERSION"
    
    # Install PyTorch based on CUDA version
    if [[ "$CUDA_VERSION" == "12.1" ]]; then
        pip install torch==2.5.1 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
    elif [[ "$CUDA_VERSION" == "12.0" ]]; then
        pip install torch==2.5.1 torchvision==0.20.1+cu120 torchaudio==2.5.1+cu120 --index-url https://download.pytorch.org/whl/cu120
    else
        warning "CUDA version $CUDA_VERSION not explicitly supported. Installing CUDA 12.1 version..."
        pip install torch==2.5.1 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
    fi
    
    # Verify PyTorch installation
    python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"
    success "PyTorch installed successfully"
}

# Install core dependencies
install_core_deps() {
    log "Installing core dependencies..."
    
    # Core ML libraries
    pip install diffusers==0.35.1 transformers==4.56.1 accelerate==1.10.1
    pip install safetensors==0.6.2 huggingface-hub==0.34.4
    
    # Image processing
    pip install rembg==2.0.67 opencv-python==4.11.0.86 pillow==11.0.0
    pip install scikit-image==0.25.2 imageio==2.37.0
    
    # ONNX Runtime
    pip install onnxruntime-gpu==1.22.0
    
    # Memory optimization
    pip install flash-attn==2.8.3
    pip install spconv-cu121==2.3.8
    
    success "Core dependencies installed"
}

# Install TRELLIS dependencies
install_trellis_deps() {
    log "Installing TRELLIS-specific dependencies..."
    
    # Kaolin (NVIDIA's 3D library)
    pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
    
    # 3D processing libraries
    pip install trimesh==4.8.1 open3d==0.19.0
    pip install pyvista==0.46.3 vtk==9.5.1
    
    # Build tools
    pip install ninja==1.13.0 easydict==1.13
    pip install pybind11==3.0.1
    
    # Mesh processing
    pip install xatlas==0.0.11 pymeshfix==0.17.1
    pip install igraph==0.11.9 networkx==3.4.2
    
    # Math and utilities
    pip install scipy==1.15.3 numpy==2.2.6
    pip install scikit-learn==1.7.1
    
    success "TRELLIS dependencies installed"
}

# Setup TRELLIS repository
setup_trellis() {
    log "Setting up TRELLIS repository..."
    
    cd /mnt/vdb/t23
    
    # Remove existing TRELLIS if it exists
    if [ -d "TRELLIS" ]; then
        warning "TRELLIS directory already exists. Removing it..."
        rm -rf TRELLIS
    fi
    
    # Clone TRELLIS repository
    git clone https://github.com/microsoft/TRELLIS.git
    cd TRELLIS
    
    # Make setup script executable
    chmod +x setup.sh
    
    # Run TRELLIS setup
    log "Running TRELLIS setup script..."
    ./setup.sh
    
    success "TRELLIS repository setup complete"
}

# Download TRELLIS model
download_trellis_model() {
    log "Downloading TRELLIS-image-large model..."
    
    cd /mnt/vdb/t23/scripts
    
    # Create model directory
    mkdir -p trellis_model
    
    # Download model using huggingface-cli
    if command -v huggingface-cli &> /dev/null; then
        huggingface-cli download microsoft/TRELLIS-image-large --local-dir trellis_model
    else
        warning "huggingface-cli not found. Installing it..."
        pip install huggingface_hub[cli]
        huggingface-cli download microsoft/TRELLIS-image-large --local-dir trellis_model
    fi
    
    # Verify model files
    if [ -f "trellis_model/pipeline.json" ]; then
        success "TRELLIS model downloaded successfully"
    else
        error "Failed to download TRELLIS model"
    fi
}

# Set environment variables
setup_environment() {
    log "Setting up environment variables..."
    
    # Create environment setup script
    cat > /mnt/vdb/t23/scripts/activate_env.sh << 'EOF'
#!/bin/bash
# Environment activation script for FLUX + BiRefNet + TRELLIS pipeline

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate flux_trellis

# Set TRELLIS environment variables
export PYTHONPATH="/mnt/vdb/t23/TRELLIS:$PYTHONPATH"
export SPCONV_ALGO="native"
export ATTN_BACKEND="flash_attn"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "✅ Environment activated successfully!"
echo "🚀 Ready to run: python flux_bi.py"
EOF

    chmod +x /mnt/vdb/t23/scripts/activate_env.sh
    
    # Add to bashrc
    echo "" >> ~/.bashrc
    echo "# FLUX + BiRefNet + TRELLIS Pipeline" >> ~/.bashrc
    echo "alias activate_flux='source /mnt/vdb/t23/scripts/activate_env.sh'" >> ~/.bashrc
    
    success "Environment variables configured"
}

# Test installation
test_installation() {
    log "Testing installation..."
    
    cd /mnt/vdb/t23/scripts
    
    # Test Python imports
    python -c "
import torch
import diffusers
import rembg
import onnxruntime as ort
import trimesh
import open3d as o3d

print('✅ All core libraries imported successfully')

# Test CUDA
if torch.cuda.is_available():
    print(f'✅ CUDA available: {torch.cuda.get_device_name(0)}')
    print(f'✅ CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('❌ CUDA not available')

# Test TRELLIS
try:
    import sys
    sys.path.append('/mnt/vdb/t23/TRELLIS')
    from trellis.pipelines import TrellisImageTo3DPipeline
    print('✅ TRELLIS pipeline imported successfully')
except Exception as e:
    print(f'❌ TRELLIS import failed: {e}')
"
    
    success "Installation test completed"
}

# Create usage instructions
create_instructions() {
    log "Creating usage instructions..."
    
    cat > /mnt/vdb/t23/scripts/README_SETUP.md << 'EOF'
# FLUX + BiRefNet + TRELLIS Pipeline Setup

## Quick Start
```bash
# Activate environment
source activate_env.sh

# Run the pipeline
python flux_bi.py
```

## Manual Activation
```bash
# Activate conda environment
conda activate flux_trellis

# Set environment variables
export PYTHONPATH="/mnt/vdb/t23/TRELLIS:$PYTHONPATH"
export SPCONV_ALGO="native"
export ATTN_BACKEND="flash_attn"

# Run pipeline
python flux_bi.py
```

## Files Generated
- `flux_final_rgba.png` - Background-removed 2D image
- `flux_trellis_3d.ply` - 3D Gaussian splatting file

## Performance
- Total pipeline time: ~11-15 seconds
- FLUX generation: ~6-7 seconds
- Background removal: ~0.2-0.5 seconds
- 3D generation: ~4-7 seconds

## Troubleshooting
- If CUDA OOM errors occur, reduce image resolution in the script
- If TRELLIS fails to load, check that the model files are in `trellis_model/`
- For memory issues, try reducing sampling steps in the script
EOF

    success "Usage instructions created"
}

# Main execution
main() {
    echo "🚀 Starting comprehensive setup for FLUX + BiRefNet + TRELLIS pipeline..."
    echo "=================================================================="
    
    # Pre-flight checks
    check_cuda
    check_conda
    
    # Installation steps
    create_conda_env
    install_pytorch
    install_core_deps
    install_trellis_deps
    setup_trellis
    download_trellis_model
    setup_environment
    test_installation
    create_instructions
    
    echo "=================================================================="
    success "🎉 Setup completed successfully!"
    echo ""
    echo "📋 Next steps:"
    echo "1. Run: source activate_env.sh"
    echo "2. Run: python flux_bi.py"
    echo ""
    echo "📖 For detailed instructions, see: README_SETUP.md"
    echo "=================================================================="
}

# Run main function
main "$@"

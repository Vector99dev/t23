#!/bin/bash
# Enhanced setup script for FLUX + MV-Adapter + TRELLIS 3D Generation Pipeline
# Supports multiple pipelines: FLUX, MV-Adapter, and TRELLIS integration

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

# Logging functions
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

info() {
    echo -e "${PURPLE}ℹ️  $1${NC}"
}

# Check if running as root
if [[ $EUID -eq 0 ]]; then
    warning "Running as root. This is recommended for system-wide installations."
fi

# Configuration
ENV_NAME="flux_mv_trellis"
PYTHON_VERSION="3.10"
CUDA_VERSION=""
TRELLIS_PATH=""
MV_ADAPTER_PATH=""
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_PATH")"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --env-name)
            ENV_NAME="$2"
            shift 2
            ;;
        --cuda-version)
            CUDA_VERSION="$2"
            shift 2
            ;;
        --trellis-path)
            TRELLIS_PATH="$2"
            shift 2
            ;;
        --mv-adapter-path)
            MV_ADAPTER_PATH="$2"
            shift 2
            ;;
        --help|-h)
            echo "Enhanced FLUX + MV-Adapter + TRELLIS Setup Script"
            echo ""
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --env-name NAME        Conda environment name (default: flux_mv_trellis)"
            echo "  --cuda-version VERSION CUDA version (auto-detect if not specified)"
            echo "  --trellis-path PATH    Path to TRELLIS repository (default: ../TRELLIS)"
            echo "  --mv-adapter-path PATH Path to MV-Adapter repository (default: ../MV-Adapter)"
            echo "  --help, -h             Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                          # Default setup"
            echo "  $0 --env-name myenv                         # Custom environment name"
            echo "  $0 --cuda-version 12.1                     # Specify CUDA version"
            echo "  $0 --trellis-path /path/to/TRELLIS         # Custom TRELLIS path"
            echo "  $0 --mv-adapter-path /path/to/MV-Adapter   # Custom MV-Adapter path"
            exit 0
            ;;
        *)
            error "Unknown option: $1"
            ;;
    esac
done

# Set default paths if not specified
if [ -z "$TRELLIS_PATH" ]; then
    TRELLIS_PATH="$PROJECT_ROOT/TRELLIS"
fi

if [ -z "$MV_ADAPTER_PATH" ]; then
    MV_ADAPTER_PATH="$PROJECT_ROOT/MV-Adapter"
fi

# Check CUDA availability and detect version
check_cuda() {
    log "Checking CUDA availability..."
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi
        if [ -z "$CUDA_VERSION" ]; then
            CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
        fi
        success "CUDA detected: Version $CUDA_VERSION"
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
    log "Creating conda environment '$ENV_NAME'..."
    
    # Check if environment already exists
    if conda env list | grep -q "$ENV_NAME"; then
        warning "Environment '$ENV_NAME' already exists. Removing it..."
        conda env remove -n "$ENV_NAME" -y
    fi
    
    conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
    success "Conda environment created"
    
    # Activate environment
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
    success "Environment activated"
}

# Install PyTorch with CUDA
install_pytorch() {
    log "Installing PyTorch with CUDA support..."
    
    # Install PyTorch based on CUDA version
    if [[ "$CUDA_VERSION" == "12.1" ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    elif [[ "$CUDA_VERSION" == "12.0" ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu120
    elif [[ "$CUDA_VERSION" == "11.8" ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        warning "CUDA version $CUDA_VERSION detected. Installing CUDA 12.1 version..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    fi
    
    # Verify PyTorch installation
    python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"
    success "PyTorch installed successfully"
}

# Install requirements from file
install_requirements() {
    log "Installing requirements from requirements.txt..."
    
    if [ -f "$SCRIPT_PATH/requirements.txt" ]; then
        pip install -r "$SCRIPT_PATH/requirements.txt"
        success "Requirements installed"
    else
        warning "requirements.txt not found. Installing core packages manually..."
        
        # Core ML libraries
        pip install diffusers==0.35.1 transformers==4.56.1 accelerate==1.10.1
        pip install safetensors==0.6.2 huggingface-hub==0.34.4
        
        # CLIP models
        pip install open-clip-torch==3.1.0
        
        # MV-Adapter dependencies
        pip install einops==0.8.0
        pip install xformers>=0.0.26
        
        # Image processing
        pip install pillow opencv-python scikit-image imageio
        
        # Background removal
        pip install rembg==2.0.67 onnxruntime-gpu==1.22.0
        
        # Memory optimization
        pip install flash-attn==2.8.3 spconv-cu121==2.3.8
        
        # 3D processing
        pip install trimesh open3d pyvista vtk
        
        # Utilities
        pip install tqdm matplotlib pandas scipy numpy scikit-learn
        
        success "Core packages installed"
    fi
}

# Setup TRELLIS repository
setup_trellis() {
    log "Setting up TRELLIS repository..."
    
    # Check if TRELLIS path exists
    if [ ! -d "$TRELLIS_PATH" ]; then
        warning "TRELLIS directory not found at $TRELLIS_PATH"
        info "Cloning TRELLIS repository..."
        
        cd "$PROJECT_ROOT"
        git clone https://github.com/microsoft/TRELLIS.git
        cd TRELLIS
    else
        cd "$TRELLIS_PATH"
    fi
    
    # Make setup script executable
    if [ -f "setup.sh" ]; then
        chmod +x setup.sh
        
        # Run TRELLIS setup with demo dependencies
        log "Running TRELLIS setup script..."
        ./setup.sh --demo
        success "TRELLIS demo dependencies installed"
    else
        warning "TRELLIS setup.sh not found. Installing dependencies manually..."
        pip install kaolin ninja easydict pybind11
    fi
    
    # Initialize git submodules (for flexicubes)
    log "Initializing TRELLIS git submodules..."
    git submodule update --init --recursive
    
    # Verify flexicubes submodule is properly initialized
    if [ ! -f "trellis/representations/mesh/flexicubes/flexicubes.py" ]; then
        warning "FlexiCubes submodule not properly initialized. Fixing..."
        rm -rf trellis/representations/mesh/flexicubes
        git submodule update --init --recursive trellis/representations/mesh/flexicubes
    fi
    
    success "TRELLIS submodules initialized"
    
    success "TRELLIS repository setup complete"
}

# Setup MV-Adapter repository
setup_mv_adapter() {
    log "Setting up MV-Adapter repository..."
    
    # Check if MV-Adapter path exists
    if [ ! -d "$MV_ADAPTER_PATH" ]; then
        warning "MV-Adapter directory not found at $MV_ADAPTER_PATH"
        info "Cloning MV-Adapter repository..."
        
        cd "$PROJECT_ROOT"
        git clone https://github.com/huanngzh/MV-Adapter.git
        cd MV-Adapter
    else
        cd "$MV_ADAPTER_PATH"
    fi
    
    # Install MV-Adapter in development mode
    if [ -f "setup.py" ]; then
        log "Installing MV-Adapter in development mode..."
        pip install -e .
        success "MV-Adapter installed successfully"
    else
        warning "MV-Adapter setup.py not found. Installing dependencies manually..."
        pip install einops xformers
    fi
    
    # Check if checkpoints directory exists and has required files
    if [ ! -d "checkpoints" ]; then
        warning "MV-Adapter checkpoints directory not found"
        info "You may need to download model weights manually"
    else
        info "MV-Adapter checkpoints directory found"
        if [ -f "checkpoints/mvadapter_t2mv_sdxl.safetensors" ]; then
            success "MV-Adapter text-to-multi-view weights found"
        fi
        if [ -f "checkpoints/mvadapter_i2mv_sdxl.safetensors" ]; then
            success "MV-Adapter image-to-multi-view weights found"
        fi
    fi
    
    success "MV-Adapter repository setup complete"
}

# Download TRELLIS model
download_trellis_model() {
    log "Downloading TRELLIS-image-large model..."
    
    cd "$SCRIPT_PATH"
    
    # Create model directory
    mkdir -p trellis_model
    
    # Check if model already exists
    if [ -f "trellis_model/pipeline.json" ]; then
        info "TRELLIS model already exists. Skipping download."
        return
    fi
    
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

# Set environment variables and create activation script
setup_environment() {
    log "Setting up environment variables..."
    
    # Create environment setup script
    cat > "$SCRIPT_PATH/activate_env.sh" << EOF
#!/bin/bash
# Environment activation script for Enhanced FLUX + TRELLIS pipeline

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

# Set environment variables
export PYTHONPATH="$TRELLIS_PATH:$MV_ADAPTER_PATH:\$PYTHONPATH"
export SPCONV_ALGO="native"
export ATTN_BACKEND="flash_attn"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Verify imports work
python -c "
import sys
sys.path.insert(0, '$TRELLIS_PATH')
sys.path.insert(0, '$MV_ADAPTER_PATH')

# Test TRELLIS
try:
    from trellis.pipelines import TrellisImageTo3DPipeline
    print('✅ TRELLIS import verified successfully')
except ImportError as e:
    print(f'❌ TRELLIS import failed: {e}')
    print('💡 Run: git submodule update --init --recursive in TRELLIS directory')

# Test MV-Adapter
try:
    from mvadapter.pipelines.pipeline_mvadapter_t2mv_sdxl import MVAdapterT2MVSDXLPipeline
    from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
    print('✅ MV-Adapter import verified successfully')
except ImportError as e:
    print(f'❌ MV-Adapter import failed: {e}')
    print('💡 Ensure MV-Adapter is properly installed')
"

# Set working directory
cd "$SCRIPT_PATH"

echo "✅ Enhanced FLUX + MV-Adapter + TRELLIS environment activated successfully!"
echo "🚀 Available scripts:"
echo "   • python flux_mv_trellis.py     # Complete FLUX → MV-Adapter → TRELLIS pipeline"
echo "   • python two_mv_trellis.py      # Two-view MV-Adapter → TRELLIS pipeline"
echo "   • python multi_trellis.py       # Multi-view MV-Adapter → TRELLIS pipeline"
echo "   • python flux_clip_guided.py    # Enhanced CLIP-guided pipeline"
echo "   • python validate_ply_simple.py # PLY validation utility"
echo ""
echo "📖 See README.md for detailed usage instructions"
EOF

    chmod +x "$SCRIPT_PATH/activate_env.sh"
    
    # Add alias to bashrc
    echo "" >> ~/.bashrc
    echo "# Enhanced FLUX + TRELLIS Pipeline" >> ~/.bashrc
    echo "alias activate_flux='source $SCRIPT_PATH/activate_env.sh'" >> ~/.bashrc
    
    success "Environment variables configured"
}

# Test installation
test_installation() {
    log "Testing installation..."
    
    cd "$SCRIPT_PATH"
    
    # Test Python imports
    python -c "
import torch
import diffusers
import open_clip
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
    sys.path.append('$TRELLIS_PATH')
    from trellis.pipelines import TrellisImageTo3DPipeline
    print('✅ TRELLIS pipeline imported successfully')
except Exception as e:
    print(f'❌ TRELLIS import failed: {e}')

# Test CLIP models
try:
    import open_clip
    model, preprocess = open_clip.create_model_and_transforms('convnext_large_d', pretrained='laion2b_s26b_b102k_augreg')
    print('✅ Enhanced CLIP model available')
except Exception as e:
    print(f'❌ Enhanced CLIP model failed: {e}')
"
    
    success "Installation test completed"
}

# Create usage instructions
create_instructions() {
    log "Creating usage instructions..."
    
    cat > "$SCRIPT_PATH/QUICK_START.md" << EOF
# Enhanced FLUX + TRELLIS Quick Start

## 🚀 Quick Start
\`\`\`bash
# Activate environment
source activate_env.sh

# Run enhanced pipeline (recommended)
python flux_clip_guided.py
\`\`\`

## 📋 Available Scripts

### 1. Enhanced CLIP-Guided Pipeline (Recommended)
\`\`\`bash
python flux_clip_guided.py
\`\`\`
- High-quality generation (1024x1024, 50 steps)
- Enhanced CLIP model (ConvNeXt Large D + LAION-2B)
- Comprehensive logging and error handling
- Configurable quality modes

### 2. Simple Pipeline
\`\`\`bash
python flux_trellis_simple.py
\`\`\`
- Lightweight version for testing
- Standard resolution (512x512)
- Minimal dependencies

### 3. BiRefNet Pipeline
\`\`\`bash
python flux_bi.py
\`\`\`
- Alternative with BiRefNet background removal
- Standard TRELLIS integration

## 🎯 Configuration

Edit \`flux_clip_guided.py\` to customize:
- **Prompt**: Change the text prompt
- **Quality**: Adjust resolution and steps
- **CLIP Guidance**: Enable/disable CLIP guidance
- **TRELLIS Parameters**: Modify 3D generation settings

## 📁 Output Files
- \`flux_clip_guided_image.png\` - High-quality 2D image
- \`flux_clip_guided_3d.ply\` - 3D Gaussian splatting file
- \`flux_clip_guided_*.log\` - Detailed execution logs

## ⚡ Performance
- **Enhanced Pipeline**: ~100-110 seconds total
- **Simple Pipeline**: ~60-80 seconds total
- **Memory Usage**: 40GB+ VRAM recommended

## 🐛 Troubleshooting
- **CUDA OOM**: Reduce resolution or steps in script
- **TRELLIS Errors**: Check model files in \`trellis_model/\`
- **Import Errors**: Ensure environment is activated
EOF

    success "Usage instructions created"
}

# Main execution
main() {
    echo "🚀 Enhanced FLUX + MV-Adapter + TRELLIS 3D Generation Pipeline Setup"
    echo "=================================================================="
    echo "Environment: $ENV_NAME"
    echo "Python: $PYTHON_VERSION"
    echo "CUDA: $CUDA_VERSION (auto-detected)"
    echo "TRELLIS Path: $TRELLIS_PATH"
    echo "MV-Adapter Path: $MV_ADAPTER_PATH"
    echo "Script Path: $SCRIPT_PATH"
    echo "=================================================================="
    
    # Pre-flight checks
    check_cuda
    check_conda
    
    # Installation steps
    create_conda_env
    install_pytorch
    install_requirements
    setup_trellis
    setup_mv_adapter
    download_trellis_model
    setup_environment
    test_installation
    create_instructions
    
    echo "=================================================================="
    success "🎉 Enhanced setup completed successfully!"
    echo ""
    echo "📋 Next steps:"
    echo "1. Run: source activate_env.sh"
    echo "2. Run: python flux_mv_trellis.py (complete pipeline)"
    echo "   or: python two_mv_trellis.py (two-view pipeline)"
    echo ""
    echo "📖 Documentation:"
    echo "   • README.md - Complete documentation"
    echo "   • QUICK_START.md - Quick start guide"
    echo "   • activate_env.sh - Environment activation"
    echo ""
    echo "🎯 Available scripts:"
    echo "   • flux_mv_trellis.py - Complete FLUX → MV-Adapter → TRELLIS pipeline"
    echo "   • two_mv_trellis.py - Two-view MV-Adapter → TRELLIS pipeline"
    echo "   • multi_trellis.py - Multi-view MV-Adapter → TRELLIS pipeline"
    echo "   • flux_clip_guided.py - Enhanced CLIP-guided pipeline"
    echo "   • validate_ply_simple.py - PLY validation"
    echo "=================================================================="
}

# Run main function
main "$@"
# Enhanced FLUX + TRELLIS 3D Generation Pipeline

A state-of-the-art pipeline for generating high-quality 3D assets from text prompts using FLUX for image generation and TRELLIS for 3D conversion. Features enhanced CLIP guidance, comprehensive error handling, and quality optimizations.

## 🌟 Key Features

- **High-Quality Generation**: 1024x1024 resolution with 50 inference steps
- **Enhanced CLIP Guidance**: ConvNeXt Large D + LAION-2B model for better alignment
- **Quality-Focused**: Configurable quality modes with optimized parameters
- **Comprehensive Logging**: Detailed execution logs with timestamps
- **Error Handling**: Robust error handling with fallback mechanisms
- **Memory Optimized**: Efficient GPU memory usage with attention slicing
- **Flexible Configuration**: Easy parameter adjustment for different quality/speed trade-offs

## 🚀 Quick Start

### Prerequisites
- NVIDIA GPU with CUDA support (40GB+ VRAM recommended)
- Miniconda or Anaconda installed
- Python 3.10

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd enhanced-flux-trellis

# Run the comprehensive setup script
chmod +x setup_environment.sh
./setup_environment.sh

# Activate environment
source activate_env.sh

# Run the enhanced pipeline
python flux_clip_guided.py
```

## 📋 Available Scripts

### 1. Enhanced CLIP-Guided Pipeline (`flux_clip_guided.py`)
**Main script with all quality enhancements**
- High-resolution generation (1024x1024)
- Enhanced CLIP model (ConvNeXt Large D + LAION-2B)
- Quality-focused approach with configurable parameters
- Comprehensive logging and error handling
- **Recommended for production use**

### 2. Simple Pipeline (`flux_trellis_simple.py`)
**Lightweight version for quick testing**
- Standard resolution (512x512)
- Basic TRELLIS integration
- Minimal dependencies
- **Good for testing and development**

### 3. BiRefNet Pipeline (`flux_bi.py`)
**Alternative with BiRefNet background removal**
- Uses BiRefNet for background removal
- Standard TRELLIS integration
- **Alternative approach for comparison**

## 🎯 Quality Configuration

The enhanced pipeline offers multiple quality modes:

```python
# In flux_clip_guided.py - Configuration options:

# Quality enhancement parameters
use_high_res = True          # 1024x1024 vs 512x512
use_quality_scheduler = True # Enhanced scheduler
use_attention_slicing = True # Memory optimization
use_clip_guidance = False    # CLIP guidance (True/False)
use_quality_mode = True      # Quality-focused generation

# Generation parameters
height, width = 1024, 1024   # Resolution
num_steps = 50              # Inference steps
guidance_scale = 8.0        # Guidance strength

# TRELLIS parameters
sparse_structure_sampler_params={
    "steps": 50,            # Sparse structure steps
    "cfg_strength": 8.0,    # CFG strength
}
slat_sampler_params={
    "steps": 50,            # SLAT steps  
    "cfg_strength": 8.5,    # CFG strength
}
```

### Quality Modes Explained:

1. **Maximum Quality** (`use_clip_guidance = False`):
   - Best image quality, no CLIP interference
   - 1024x1024 resolution, 50 steps
   - Enhanced scheduler and attention slicing

2. **Balanced Mode** (`use_clip_guidance = True`):
   - Good quality with better alignment
   - CLIP guidance for improved prompt adherence
   - Same high-resolution settings

3. **Speed Mode** (modify parameters):
   - Reduce steps to 25, resolution to 512x512
   - Lower CFG strength for faster generation

## 📊 Performance Benchmarks

### Enhanced Pipeline Performance:
- **Pipeline Loading**: ~50-55 seconds
- **Image Generation**: ~40 seconds (1024x1024, 50 steps)
- **3D Generation**: ~10-15 seconds (50 steps each)
- **Total Time**: ~100-110 seconds

### Quality Improvements:
- **Resolution**: 4x increase (512² → 1024²)
- **Steps**: 2x increase (25 → 50 steps)
- **CLIP Model**: ConvNeXt Large D (75.9% vs 62.9% ImageNet accuracy)
- **Better Alignment**: Same model as validation system

## 📁 Model Files and Output

### Model Files
The pipeline uses the following model files (automatically downloaded by setup script):

**TRELLIS Model Directory (`trellis_model/`)**:
- `pipeline.json`: TRELLIS pipeline configuration
- `slat_enc_swin8_B_64l8_fp16.*`: SLAT encoder model files
- `slat_flow_img_dit_L_64l8p2_fp16.*`: SLAT flow model files  
- `slat_dec_gs_swin8_B_64l8gs32_fp16.*`: SLAT Gaussian splatting decoder
- `slat_dec_mesh_swin8_B_64l8m256c_fp16.*`: SLAT mesh decoder
- `ss_enc_conv3d_16l8_fp16.*`: Sparse structure encoder
- `ss_flow_img_dit_L_16l8_fp16.*`: Sparse structure flow model
- `ss_dec_conv3d_16l8_fp16.*`: Sparse structure decoder

**Model Download**: The setup script automatically downloads these models (~14GB total).

### Output Files
- `flux_clip_guided_image.png` - High-quality 2D image
- `flux_clip_guided_3d.ply` - 3D Gaussian splatting file
- `flux_clip_guided_YYYYMMDD_HHMMSS.log` - Detailed execution log

## 🔧 Customization

### Modify Generation Parameters:
```python
# In flux_clip_guided.py
base_prompt = "your custom prompt here"
height, width = 1024, 1024  # Resolution
num_steps = 50             # Quality vs speed
guidance_scale = 8.0       # Prompt adherence
```

### Adjust TRELLIS Quality:
```python
# Higher quality (slower)
sparse_structure_sampler_params={
    "steps": 75,           # More steps
    "cfg_strength": 10.0,  # Stronger guidance
}

# Faster generation
sparse_structure_sampler_params={
    "steps": 25,           # Fewer steps
    "cfg_strength": 5.0,   # Weaker guidance
}
```

## 🛠️ Troubleshooting

### Common Issues:

1. **CUDA Out of Memory**:
   ```python
   # Reduce resolution
   height, width = 512, 512
   
   # Reduce steps
   num_steps = 25
   ```

2. **TRELLIS Import Errors**:
   ```bash
   # Ensure TRELLIS submodules are initialized
   cd /path/to/TRELLIS
   git submodule update --init --recursive
   ```

3. **TRELLIS Model Loading Failures**:
   - Check that `trellis_model/` directory exists
   - Verify all model files are downloaded correctly (run setup script)
   - Check GPU memory availability (40GB+ VRAM recommended)
   - Ensure TRELLIS repository is properly cloned and submodules initialized

4. **CLIP Guidance Issues**:
   - Set `use_clip_guidance = False` for maximum quality
   - Check CLIP model availability

### Memory Optimization:
```python
# Enable memory optimizations
use_attention_slicing = True
use_quality_scheduler = True

# Reduce memory usage
torch.cuda.empty_cache()
gc.collect()
```

## 📈 Validation Integration

This pipeline uses the same CLIP model as the validation system:
- **Model**: ConvNeXt Large D + LAION-2B
- **Training**: `laion2b_s26b_b102k_augreg`
- **Accuracy**: 75.9% ImageNet zero-shot
- **Benefits**: Consistent scoring with validation metrics

## 🔬 Technical Details

### Enhanced CLIP Model:
- **Architecture**: ConvNeXt Large D
- **Pre-training**: LAION-2B dataset
- **Embedding Size**: 768 dimensions
- **Normalization**: Enhanced contrast (×3) for better alignment

### TRELLIS Parameters:
- **Sparse Structure Sampler**: Handles 3D geometry
- **SLAT Sampler**: Handles appearance and textures
- **CFG Strength**: Controls guidance strength
- **Steps**: Controls quality vs speed trade-off

### Memory Management:
- Attention slicing for large models
- Automatic GPU memory cleanup
- Optimized tensor operations
- Efficient model loading

## 📄 License

[Add your license here]

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📚 References

- [FLUX Paper](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- [TRELLIS Paper](https://github.com/microsoft/TRELLIS)
- [ConvNeXt Paper](https://arxiv.org/abs/2201.03545)
- [LAION-2B Dataset](https://laion.ai/blog/laion-5b/)

## 🙏 Acknowledgments

- Black Forest Labs for FLUX model
- Microsoft Research for TRELLIS
- LAION for the dataset
- OpenCLIP for the CLIP implementation
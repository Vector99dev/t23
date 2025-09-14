# Enhanced FLUX + MV-Adapter + TRELLIS 3D Generation Pipeline

A comprehensive pipeline ecosystem for generating high-quality 3D assets from text prompts. Features multiple generation approaches: FLUX for image generation, MV-Adapter for multi-view synthesis, and TRELLIS for 3D conversion. Includes enhanced CLIP guidance, comprehensive error handling, and quality optimizations.

## 🌟 Key Features

### 🎨 Multiple Generation Pipelines
- **Complete Pipeline**: FLUX → MV-Adapter → TRELLIS (text → image → multi-view → 3D)
- **Two-View Pipeline**: MV-Adapter → TRELLIS (text → 2 views → 3D) - faster processing
- **Multi-View Pipeline**: MV-Adapter → TRELLIS (text → 6 views → 3D) - highest quality
- **Direct Pipeline**: FLUX → TRELLIS (text → image → 3D) - traditional approach

### 🚀 Advanced Capabilities
- **High-Quality Generation**: 1024x1024 resolution with 50 inference steps
- **Enhanced CLIP Guidance**: ConvNeXt Large D + LAION-2B model for better alignment
- **Multi-View Synthesis**: MV-Adapter for generating consistent multi-view images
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

# Run any of the available pipelines
python flux_mv_trellis.py      # Complete FLUX → MV-Adapter → TRELLIS pipeline
python two_mv_trellis.py       # Two-view MV-Adapter → TRELLIS pipeline  
python multi_trellis.py        # Multi-view MV-Adapter → TRELLIS pipeline
python flux_clip_guided.py     # Direct FLUX → TRELLIS pipeline
```

## 📋 Available Scripts

### 1. Complete Pipeline (`flux_mv_trellis.py`) ⭐ **RECOMMENDED**
**Full FLUX → MV-Adapter → TRELLIS pipeline**
- FLUX generates high-quality image from text prompt
- MV-Adapter converts single image to 6 multi-view images
- TRELLIS generates 3D asset from multi-view images
- Memory-optimized with proper model cleanup
- **Best quality and consistency**

### 2. Two-View Pipeline (`two_mv_trellis.py`) ⚡ **FAST**
**MV-Adapter → TRELLIS with 2 views**
- MV-Adapter generates 2 views (front + side)
- TRELLIS generates 3D from 2 views
- Faster processing than 6-view approach
- **Good balance of speed and quality**

### 3. Multi-View Pipeline (`multi_trellis.py`) 🎯 **HIGH QUALITY**
**MV-Adapter → TRELLIS with 6 views**
- MV-Adapter generates 6 views (full 360° coverage)
- TRELLIS generates 3D from 6 views
- Highest quality multi-view approach
- **Maximum quality for complex objects**

### 4. Direct Pipeline (`flux_clip_guided.py`) 🔄 **TRADITIONAL**
**FLUX → TRELLIS direct conversion**
- FLUX generates high-quality image from text prompt
- TRELLIS directly converts image to 3D
- Enhanced CLIP guidance available
- **Traditional single-image approach**

### 5. Legacy Pipelines
- `flux_trellis_simple.py` - Simple version for testing
- `flux_bi.py` - Alternative with BiRefNet background removal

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

### Pipeline Performance Comparison:

| Pipeline | FLUX | MV-Adapter | TRELLIS | Total Time | Quality |
|----------|------|------------|---------|------------|---------|
| **Complete** (`flux_mv_trellis.py`) | 40s | 17s | 13s | **~70s** | ⭐⭐⭐⭐⭐ |
| **Two-View** (`two_mv_trellis.py`) | - | 8s | 13s | **~21s** | ⭐⭐⭐⭐ |
| **Multi-View** (`multi_trellis.py`) | - | 15s | 13s | **~28s** | ⭐⭐⭐⭐⭐ |
| **Direct** (`flux_clip_guided.py`) | 40s | - | 13s | **~53s** | ⭐⭐⭐ |

### Quality Improvements:
- **Resolution**: 4x increase (512² → 1024²)
- **Steps**: 2x increase (25 → 50 steps)
- **CLIP Model**: ConvNeXt Large D (75.9% vs 62.9% ImageNet accuracy)
- **Multi-View**: Consistent 360° coverage with MV-Adapter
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

**MV-Adapter Model Directory (`MV-Adapter/checkpoints/`)**:
- `mvadapter_t2mv_sdxl.safetensors`: Text-to-multi-view weights
- `mvadapter_i2mv_sdxl.safetensors`: Image-to-multi-view weights

**Model Download**: The setup script automatically downloads these models (~14GB TRELLIS + ~5GB MV-Adapter).

### Output Files

**Complete Pipeline (`flux_mv_trellis.py`)**:
- `flux_generated_image.png` - FLUX-generated image
- `multiview_images/` - 6 multi-view images (1_view.png to 6_view.png)
- `flux_mv_trellis_3d.ply` - Final 3D Gaussian splatting file

**Two-View Pipeline (`two_mv_trellis.py`)**:
- `two_view_images/` - 2 multi-view images (front_view.png, side_view.png)
- `two_view_3d_gaussian.ply` - 3D Gaussian splatting file

**Multi-View Pipeline (`multi_trellis.py`)**:
- `multiview_images/` - 6 multi-view images
- `multiview_3d_gaussian.ply` - 3D Gaussian splatting file

**Direct Pipeline (`flux_clip_guided.py`)**:
- `flux_clip_guided_image.png` - High-quality 2D image
- `flux_clip_guided_3d.ply` - 3D Gaussian splatting file

**All pipelines generate**:
- `*_YYYYMMDD_HHMMSS.log` - Detailed execution logs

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
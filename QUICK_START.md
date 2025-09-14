# Quick Start Guide

Get up and running with the Enhanced FLUX + MV-Adapter + TRELLIS Pipeline in minutes!

## 🚀 Installation

### Prerequisites
- NVIDIA GPU with CUDA support (40GB+ VRAM recommended)
- Miniconda or Anaconda
- Python 3.10
- ~15GB free disk space (for model files)

### One-Command Setup
```bash
# Clone and setup
git clone <your-repo-url>
cd enhanced-flux-trellis/scripts
chmod +x setup_environment.sh
./setup_environment.sh

# Activate environment
source activate_env.sh

# Verify TRELLIS model setup (optional)
python verify_trellis_model.py

# Run the pipeline
python flux_clip_guided.py
```

### What Gets Downloaded
The setup script automatically downloads:
- **FLUX model**: ~12GB (from Hugging Face)
- **TRELLIS model**: ~14GB (to `trellis_model/` directory)
- **MV-Adapter models**: ~5GB (to `MV-Adapter/checkpoints/` directory)
- **CLIP models**: ~1GB (ConvNeXt Large D + LAION-2B)
- **Python dependencies**: ~2GB

## 📋 Available Scripts

### 1. Complete Pipeline ⭐ **RECOMMENDED**
```bash
python flux_mv_trellis.py
```
**Features:**
- FLUX → MV-Adapter → TRELLIS (text → image → multi-view → 3D)
- High-quality generation (1024x1024, 50 steps)
- 6 multi-view images for consistent 3D reconstruction
- Memory-optimized with proper model cleanup

**Performance:** ~70 seconds total

### 2. Two-View Pipeline ⚡ **FAST**
```bash
python two_mv_trellis.py
```
**Features:**
- MV-Adapter → TRELLIS (text → 2 views → 3D)
- Generates front + side views only
- Faster processing than 6-view approach
- Good balance of speed and quality

**Performance:** ~21 seconds total

### 3. Multi-View Pipeline 🎯 **HIGH QUALITY**
```bash
python multi_trellis.py
```
**Features:**
- MV-Adapter → TRELLIS (text → 6 views → 3D)
- Full 360° coverage with 6 views
- Highest quality multi-view approach
- Best for complex objects

**Performance:** ~28 seconds total

### 4. Direct Pipeline 🔄 **TRADITIONAL**
```bash
python flux_clip_guided.py
```
**Features:**
- FLUX → TRELLIS (text → image → 3D)
- Enhanced CLIP guidance available
- Traditional single-image approach
- High-quality generation (1024x1024, 50 steps)

**Performance:** ~53 seconds total

## 🎯 Configuration

### Modify the Prompt
Edit any pipeline script:
```python
# In flux_mv_trellis.py, two_mv_trellis.py, multi_trellis.py, or flux_clip_guided.py
base_prompt = "your custom prompt here"
```

### Adjust Quality Settings
```python
# High quality (slower)
height, width = 1024, 1024
num_steps = 50
guidance_scale = 8.0

# Fast generation
height, width = 512, 512
num_steps = 25
guidance_scale = 7.5
```

### Enable/Disable CLIP Guidance
```python
use_clip_guidance = False  # Maximum quality (recommended)
use_clip_guidance = True   # Better alignment
```

## 📁 Output Files

After running any pipeline, you'll find:

**Complete Pipeline (`flux_mv_trellis.py`)**:
- `flux_generated_image.png` - FLUX-generated image
- `multiview_images/` - 6 multi-view images
- `flux_mv_trellis_3d.ply` - Final 3D file

**Two-View Pipeline (`two_mv_trellis.py`)**:
- `two_view_images/` - 2 multi-view images
- `two_view_3d_gaussian.ply` - 3D file

**Multi-View Pipeline (`multi_trellis.py`)**:
- `multiview_images/` - 6 multi-view images
- `multiview_3d_gaussian.ply` - 3D file

**Direct Pipeline (`flux_clip_guided.py`)**:
- `flux_clip_guided_image.png` - High-quality 2D image
- `flux_clip_guided_3d.ply` - 3D file

**All pipelines generate**:
- `*_*.log` - Detailed execution logs

## 🐛 Common Issues

### CUDA Out of Memory
```python
# Reduce resolution
height, width = 512, 512

# Reduce steps
num_steps = 25
```

### TRELLIS Import Errors
```bash
# Ensure TRELLIS is properly set up
cd /path/to/TRELLIS
git submodule update --init --recursive
```

### Model Loading Failures
- Check that `trellis_model/` directory exists
- Verify you have enough disk space
- Ensure GPU memory is available

## 📊 Performance Tips

### For Maximum Quality:
- Use `flux_clip_guided.py`
- Set `use_clip_guidance = False`
- Use 1024x1024 resolution
- Use 50+ steps

### For Faster Generation:
- Use `flux_trellis_simple.py`
- Reduce resolution to 512x512
- Reduce steps to 25
- Lower CFG strength

### Memory Optimization:
- Close other GPU applications
- Use attention slicing (enabled by default)
- Monitor GPU memory usage

## 🎨 Example Prompts

### Jewelry
```
"gold locket with heart-shaped frame for jewelry"
"silver ring with diamond setting"
"pearl necklace with vintage clasp"
```

### Objects
```
"blue and silver propeller plane on runway"
"green and black camera bag with vintage design"
"wooden chess set with hand-carved pieces"
```

### Characters
```
"fantasy warrior with golden armor"
"steampunk robot with brass gears"
"magical wizard with crystal staff"
```

## 🔧 Troubleshooting

### Common Issues

**1. TRELLIS Model Not Found**
```bash
# Verify model files are downloaded
python verify_trellis_model.py

# Re-run setup if needed
./setup_environment.sh
```

**2. GPU Memory Issues**
```bash
# Check GPU memory
nvidia-smi

# Reduce resolution in flux_clip_guided.py
height, width = 512, 512  # Instead of 1024, 1024
```

**3. TRELLIS Import Errors**
```bash
# Initialize TRELLIS submodules
cd /mnt/vdb/t23/TRELLIS
git submodule update --init --recursive
```

**4. Model Download Issues**
```bash
# Manual download of TRELLIS model
huggingface-cli download microsoft/TRELLIS-image-large --local-dir trellis_model
```

## 📖 Next Steps

1. **Verify Setup**: Run `python verify_trellis_model.py` to ensure everything is working
2. **Read the full documentation**: [README.md](README.md)
3. **Learn about configuration**: Edit the scripts to customize
4. **Join the community**: Check out discussions and issues
5. **Contribute**: See [CONTRIBUTING.md](CONTRIBUTING.md)

## 🆘 Getting Help

- **Issues**: Create a GitHub issue for bugs
- **Discussions**: Use GitHub discussions for questions
- **Documentation**: Check README.md for detailed info
- **Verification**: Run `python verify_trellis_model.py` to diagnose setup issues

Happy generating! 🎉

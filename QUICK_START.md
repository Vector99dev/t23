# Quick Start Guide

Get up and running with the Enhanced FLUX + TRELLIS Pipeline in minutes!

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
- **CLIP models**: ~1GB (ConvNeXt Large D + LAION-2B)
- **Python dependencies**: ~2GB

## 📋 Available Scripts

### 1. Enhanced CLIP-Guided Pipeline (Recommended)
```bash
python flux_clip_guided.py
```
**Features:**
- High-quality generation (1024x1024, 50 steps)
- Enhanced CLIP model (ConvNeXt Large D + LAION-2B)
- Comprehensive logging and error handling
- Configurable quality modes

**Performance:** ~100-110 seconds total

### 2. Simple Pipeline
```bash
python flux_trellis_simple.py
```
**Features:**
- Lightweight version for testing
- Standard resolution (512x512)
- Minimal dependencies

**Performance:** ~60-80 seconds total

### 3. BiRefNet Pipeline
```bash
python flux_bi.py
```
**Features:**
- Alternative with BiRefNet background removal
- Standard TRELLIS integration

**Performance:** ~80-100 seconds total

## 🎯 Configuration

### Modify the Prompt
Edit `flux_clip_guided.py`:
```python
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

After running the pipeline, you'll find:
- `flux_clip_guided_image.png` - High-quality 2D image
- `flux_clip_guided_3d.ply` - 3D Gaussian splatting file
- `flux_clip_guided_*.log` - Detailed execution logs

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

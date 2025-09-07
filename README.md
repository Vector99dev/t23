# FLUX + BiRefNet + TRELLIS Pipeline

A complete pipeline for generating high-quality 3D assets from text prompts using FLUX for image generation, BiRefNet for background removal, and TRELLIS for 3D generation.

## 🚀 Quick Start

### Prerequisites
- NVIDIA GPU with CUDA support
- Miniconda or Anaconda installed
- At least 40GB GPU memory recommended

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-name>

# Run the comprehensive setup script
chmod +x setup_environment.sh
./setup_environment.sh

# Activate environment
source activate_env.sh

# Run the pipeline
python flux_bi.py
```

## 📋 What It Does

1. **Text-to-Image**: Generates 2D images using FLUX
2. **Background Removal**: Removes background using BiRefNet
3. **3D Generation**: Creates 3D Gaussian splatting using TRELLIS

## 📁 Output Files

- `flux_final_rgba.png` - Background-removed 2D image
- `flux_trellis_3d.ply` - 3D Gaussian splatting file

## ⚡ Performance

- **Total pipeline time**: ~11-15 seconds
- **FLUX generation**: ~6-7 seconds
- **Background removal**: ~0.2-0.5 seconds
- **3D generation**: ~4-7 seconds

## 🎯 Features

- **High-quality 3D generation** with 1024px resolution
- **Memory-optimized** for efficient GPU usage
- **Single-script execution** for easy deployment
- **Comprehensive setup** with error handling

## 🔧 Customization

Edit `flux_bi.py` to modify:
- **Prompt**: Change the text prompt for image generation
- **Quality settings**: Adjust sampling steps and resolution
- **Output formats**: Modify 3D generation parameters

## 🐛 Troubleshooting

- **CUDA OOM errors**: Reduce image resolution in the script
- **TRELLIS loading fails**: Check that model files are in `trellis_model/`
- **Memory issues**: Try reducing sampling steps

## 📄 License

[Add your license here]

## 🤝 Contributing

[Add contribution guidelines here]

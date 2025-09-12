# ===============================================
# FLUX + TRELLIS 3D Generation Pipeline (Simplified)
# ===============================================

from diffusers import DiffusionPipeline
import torch
import numpy as np
from PIL import Image
import time
import random

# TRELLIS imports for 3D generation
import sys
import os

base_prompt = "shimmering metallic ore samples."

# Set TRELLIS environment variables
os.environ['SPCONV_ALGO'] = 'native'
os.environ['ATTN_BACKEND'] = 'flash_attn'

try:
    # Import TRELLIS from local directory to avoid circular import
    sys.path.insert(0, "/mnt/vdb/t23/TRELLIS")
    from trellis.pipelines import TrellisImageTo3DPipeline
    import trimesh
    TRELLIS_AVAILABLE = True
    print("✅ TRELLIS 3D generation available")
except ImportError as e:
    print(f"❌ TRELLIS not available: {e}")
    TRELLIS_AVAILABLE = False

# ----------------------------
# 1️⃣ Setup FLUX
# ----------------------------
print("🚀 Setting up FLUX model...")
flux_model_name = "black-forest-labs/FLUX.1-dev"
flux_pipe = DiffusionPipeline.from_pretrained(
    flux_model_name,
    torch_dtype=torch.float16
).to("cuda")
print("✅ FLUX model loaded successfully")

# ----------------------------
# 2️⃣ Setup TRELLIS 3D generation
# ----------------------------
trellis_pipeline = None
use_trellis_3d = False

if TRELLIS_AVAILABLE:
    try:
        print("🚀 Setting up TRELLIS model...")
        # Load TRELLIS image-to-3D pipeline
        print("Loading TRELLIS-image-large model...")
        trellis_model_path = "/mnt/vdb/t23/scripts/trellis_model"
        trellis_pipeline = TrellisImageTo3DPipeline.from_pretrained(trellis_model_path)
        trellis_pipeline.to("cuda")
        print("✅ TRELLIS-image-large loaded successfully")
        use_trellis_3d = True
    except Exception as e:
        print(f"❌ TRELLIS setup failed: {e}")
        trellis_pipeline = None
        use_trellis_3d = False
else:
    use_trellis_3d = False
    print("❌ TRELLIS not available")

# ----------------------------
# 3️⃣ Prompt & generation parameters
# ----------------------------
prompt = base_prompt + ". Single object. RBNBICN, white background, isometric perspective"
height, width = 512, 512
num_steps = 25

# Generate random seed for each run
random_seed = random.randint(0, 2**32 - 1)
print(f"🎲 Using random seed: {random_seed}")

# Fixed parameters for consistent quality
guidance_scale = 7.5
num_steps = 25

generator = torch.Generator(device="cuda").manual_seed(random_seed)

# ----------------------------
# 4️⃣ Generate image with FLUX
# ----------------------------
print("🎨 Generating 2D image with FLUX...")
start_time = time.time()
flux_image = flux_pipe(
    prompt,
    height=height,
    width=width,
    num_inference_steps=num_steps,
    guidance_scale=guidance_scale,
    generator=generator
).images[0]

flux_time = time.time()
print(f"✅ FLUX generation done in {flux_time - start_time:.2f} seconds")

# Save the FLUX image in the same directory as the script
script_dir = os.path.dirname(os.path.abspath(__file__))
flux_image_path = os.path.join(script_dir, "flux_image.png")
flux_image.save(flux_image_path)
print(f"✅ FLUX image saved as {flux_image_path}")

# Initialize PLY path for summary
ply_path = os.path.join(script_dir, "flux_trellis_3d.ply")

# Clear GPU memory after FLUX generation
torch.cuda.empty_cache()

# ----------------------------
# 5️⃣ Generate 3D asset with TRELLIS (with built-in background removal)
# ----------------------------
if use_trellis_3d and trellis_pipeline is not None:
    print("🎮 Generating 3D asset with TRELLIS...")
    print("ℹ️  TRELLIS will handle background removal automatically")
    
    try:
        # Convert PIL image to RGB (TRELLIS expects RGB)
        rgb_image = flux_image.convert("RGB")
        
        # Upscale image for better quality
        if max(rgb_image.size) < 1024:
            ratio = 1024 / max(rgb_image.size)
            new_size = (int(rgb_image.width * ratio), int(rgb_image.height * ratio))
            print(f"Upscaling image from {rgb_image.size} to {new_size} for higher quality")
            rgb_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Clear GPU memory before generation
        torch.cuda.empty_cache()
        
        # Generate 3D assets using TRELLIS (with built-in background removal)
        outputs = trellis_pipeline.run(
            rgb_image,
            seed=42,
            formats=["gaussian"],  # Only generate Gaussian splatting
            preprocess_image=True,  # This enables TRELLIS's built-in background removal
            sparse_structure_sampler_params={
                "steps": 25,
                "cfg_strength": 6.0,
                "cfg_interval": [0.3, 1.0],
                "rescale_t": 3.0,
            },
            slat_sampler_params={
                "steps": 25,
                "cfg_strength": 2.5,
                "cfg_interval": [0.3, 1.0],
                "rescale_t": 3.0,
            },
        )
        
        # Save Gaussian splatting PLY
        if "gaussian" in outputs and outputs["gaussian"] is not None:
            gaussian = outputs["gaussian"]
            if isinstance(gaussian, list):
                gaussian = gaussian[0]
            
            ply_path = os.path.join(script_dir, "flux_trellis_3d.ply")
            gaussian.save_ply(ply_path)
            print(f"✅ Gaussian splatting PLY saved: {ply_path}")
        
        trellis_time = time.time()
        print(f"✅ 3D generation done in {trellis_time - flux_time:.2f} seconds")
        
        # ----------------------------
        # 🎯 Pipeline Summary
        # ----------------------------
        print("\n" + "="*50)
        print("🎯 FLUX + TRELLIS Pipeline Complete!")
        print("="*50)
        print(f"📷 2D Image: {flux_image_path}")
        print(f"🎮 3D Asset: {ply_path} (Gaussian splatting)")
        print(f"⏱️  Total pipeline time: {trellis_time - start_time:.2f} seconds")
        print(f"   • FLUX generation: {flux_time - start_time:.2f}s")
        print(f"   • 3D generation: {trellis_time - flux_time:.2f}s")
        print(f"   • Background removal: Handled automatically by TRELLIS")
        print("="*50)
        
    except Exception as e:
        print(f"❌ TRELLIS 3D generation failed: {e}")
        import traceback
        traceback.print_exc()
else:
    print("❌ TRELLIS 3D generation not available")
    print(f"⏱️  Total pipeline time: {flux_time - start_time:.2f} seconds")
    print(f"   • FLUX generation: {flux_time - start_time:.2f}s")
    print(f"   • 3D generation: Skipped")

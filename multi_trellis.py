#!/usr/bin/env python3
"""
Multi-View 3D Generation Pipeline using MV-Adapter + TRELLIS
============================================================

This script implements a complete text-to-3D pipeline:
1. MV-Adapter: Text → Multi-view images (6 views: 1, 2, 3, 4, 5, 6 in TRELLIS-friendly order)
2. TRELLIS: Multi-view images → 3D asset

Features:
- Automatic FLUX cache cleanup to prevent disk space issues
- Configurable view angles and generation parameters
- Built-in error handling and progress tracking
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
import time
import random
import shutil
import argparse
from pathlib import Path

# =============================================================================
# CONFIGURATION - Modify these variables as needed
# =============================================================================
base_prompt = "rocky arch over canyon."
PROMPT = base_prompt + "  A single object. 3D Game Object model. RBNBICN. Realistic materials, accurate colors, proper lighting, high quality textures, photorealistic rendering, natural color saturation, professional 3D asset."  # Change this prompt as needed
OUTPUT_DIR = "test_output"  # Output directory (will be created in script's directory)
SEED = None  # Set to None for random seed, or specify a number for reproducible results
CLEAN_CACHE = False  # Set to True to clean FLUX cache before generation
SKIP_3D = False  # Set to True to only generate images, skip 3D generation

# Set environment variables for optimal performance
os.environ['SPCONV_ALGO'] = 'native'
os.environ['ATTN_BACKEND'] = 'flash_attn'

def cleanup_flux_cache():
    """Clean up FLUX cache to prevent disk space issues"""
    print("🧹 Cleaning up FLUX cache...")
    
    # Common cache locations
    cache_paths = [
        os.path.expanduser("~/.cache/huggingface/hub"),
        "/tmp/huggingface_cache",
        os.path.expanduser("~/.cache/diffusers"),
    ]
    
    flux_patterns = ["*FLUX*", "*flux*", "*black-forest-labs*"]
    
    total_freed = 0
    for cache_path in cache_paths:
        if os.path.exists(cache_path):
            try:
                for pattern in flux_patterns:
                    for item in Path(cache_path).glob(pattern):
                        if item.is_dir():
                            size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
                            shutil.rmtree(item)
                            total_freed += size
                            print(f"  ✅ Removed {item.name} ({size / (1024**3):.2f} GB)")
            except Exception as e:
                print(f"  ⚠️  Warning: Could not clean {cache_path}: {e}")
    
    if total_freed > 0:
        print(f"🎯 Total space freed: {total_freed / (1024**3):.2f} GB")
    else:
        print("  ℹ️  No FLUX cache found to clean")

def setup_mv_adapter():
    """Setup MV-Adapter for multi-view image generation"""
    print("🚀 Setting up MV-Adapter...")
    
    try:
        # Import MV-Adapter dependencies
        import torch
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from mvadapter.pipelines.pipeline_mvadapter_t2mv_sdxl import MVAdapterT2MVSDXLPipeline
        from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
        
        # Setup paths
        mv_adapter_dir = "/mnt/vdb/t23/MV-Adapter"
        adapter_path = f"{mv_adapter_dir}/checkpoints"
        
        # Base model configuration
        base_model = "stabilityai/stable-diffusion-xl-base-1.0"
        vae_model = "madebyollin/sdxl-vae-fp16-fix"
        
        print(f"📥 Loading MV-Adapter pipeline...")
        print(f"   Base model: {base_model}")
        print(f"   Adapter path: {adapter_path}")
        
        # Load VAE
        vae = AutoencoderKL.from_pretrained(vae_model)
        
        # Create pipeline
        pipe = MVAdapterT2MVSDXLPipeline.from_pretrained(
            base_model, 
            vae=vae,
            torch_dtype=torch.float16
        )
        
        # Setup scheduler
        pipe.scheduler = ShiftSNRScheduler.from_scheduler(
            pipe.scheduler,
            shift_mode="interpolated",
            shift_scale=8.0,
            scheduler_class=DDPMScheduler,
        )
        
        # Initialize adapter
        pipe.init_custom_adapter(num_views=6)
        pipe.load_custom_adapter(
            adapter_path, 
            weight_name="mvadapter_t2mv_sdxl.safetensors"
        )
        
        pipe.to(device="cuda", dtype=torch.float16)
        pipe.cond_encoder.to(device="cuda", dtype=torch.float16)
        
        # Enable VAE slicing for lower memory usage
        pipe.enable_vae_slicing()
        
        print("✅ MV-Adapter loaded successfully")
        return pipe
        
    except Exception as e:
        print(f"❌ MV-Adapter setup failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_multiview_images(mv_pipeline, prompt, output_dir, seed=42):
    """Generate 6 multi-view images using MV-Adapter (numbered 1,2,3,4,5,6 for TRELLIS-friendly order)"""
    print("🎨 Generating multi-view images...")
    
    # Define the 6 views with CORRECT MV-Adapter camera order
    # Input: [0, 45, 90, 180, 270, 315] -> MV-Adapter applies [x-90] internally
    views = [
        {"name": "1", "angle": 0},    # Image 0: 0° input -> -90° actual (back)
        {"name": "2", "angle": 45},   # Image 1: 45° input -> -45° actual (back-left)
        {"name": "3", "angle": 90},   # Image 2: 90° input -> 0° actual (right)
        {"name": "4", "angle": 180},  # Image 3: 180° input -> 90° actual (front)
        {"name": "5", "angle": 270},  # Image 4: 270° input -> 180° actual (left)
        {"name": "6", "angle": 315}   # Image 5: 315° input -> 225° actual (front-left)
    ]
    
    generated_images = []
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Import MV-Adapter utilities
        from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho
        from mvadapter.utils.mesh_utils import get_orthogonal_camera
        
        print(f"📝 Prompt: {prompt}")
        print(f"🎲 Seed: {seed}")
        
        # Setup generation parameters - Optimized for realism
        num_views = 6  # Enhanced to 6 views for better 3D reconstruction
        height, width = 768, 768  # Must be divisible by 8 for MV-Adapter
        num_inference_steps = 80  # Increased for much better quality
        guidance_scale = 7.0  # Official guidance scale
        azimuth_deg = [0, 45, 90, 180, 270, 315]  # 6 views: 1, 2, 3, 4, 5, 6 (MV-Adapter input order)
        
        # Prepare cameras for the 6 views (matching official MV-Adapter parameters)
        cameras = get_orthogonal_camera(
            elevation_deg=[0] * num_views,  # Level view
            distance=[1.8] * num_views,  # Official distance
            left=-0.55,
            right=0.55,
            bottom=-0.55,
            top=0.55,
            azimuth_deg=[x - 90 for x in azimuth_deg],  # Official transformation
            device="cuda",
        )
        
        # Get Plucker embeddings for camera conditioning
        plucker_embeds = get_plucker_embeds_from_cameras_ortho(
            cameras.c2w, [1.1] * num_views, width
        )
        control_images = ((plucker_embeds + 1.0) / 2.0).clamp(0, 1)
        
        # Setup generator
        generator = torch.Generator(device="cuda").manual_seed(seed) if seed != -1 else None
        
        # Generate multi-view images - CORRECTED APPROACH
        print("🎯 Running MV-Adapter inference...")
        image_start_time = time.time()
        images = mv_pipeline(
            prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_views,  # Generate all views at once
            control_image=control_images,
            control_conditioning_scale=1.0,
            negative_prompt="watermark, ugly, deformed, noisy, blurry, low contrast, oversaturated colors, unrealistic colors, artificial lighting, cartoonish, plastic appearance, fake materials, incorrect color balance, washed out colors, neon colors, fluorescent colors, unnatural reflections, low quality, pixelated, distorted, unrealistic proportions, bad anatomy, poor lighting, amateur, unprofessional",
            max_sequence_length=214,
            generator=generator
        ).images
        image_generation_time = time.time() - image_start_time
        print(f"⏱️  Image generation time: {image_generation_time:.2f} seconds")
        
        # Save individual view images
        for i, image in enumerate(images):
            if i < len(views):
                view_name = views[i]["name"]
                view_path = os.path.join(output_dir, f"{view_name}_view.png")
                image.save(view_path)
                generated_images.append(view_path)
                print(f"  ✅ Generated {view_name} view: {view_path}")
        
        print(f"✅ Generated {len(generated_images)} multi-view images")
        return generated_images, image_generation_time
        
    except Exception as e:
        print(f"❌ Multi-view generation failed: {e}")
        import traceback
        traceback.print_exc()
        return [], 0.0

def setup_trellis():
    """Setup TRELLIS for 3D generation from multi-view images"""
    print("🚀 Setting up TRELLIS...")
    
    try:
        # Add TRELLIS to path
        sys.path.insert(0, "/mnt/vdb/t23/TRELLIS")
        from trellis.pipelines import TrellisImageTo3DPipeline
        
        # Load TRELLIS model
        trellis_model_path = "/mnt/vdb/t23/scripts/trellis_model"
        print(f"📥 Loading TRELLIS model from: {trellis_model_path}")
        
        pipeline = TrellisImageTo3DPipeline.from_pretrained(trellis_model_path)
        pipeline.to("cuda")
        
        print("✅ TRELLIS loaded successfully")
        return pipeline
        
    except Exception as e:
        print(f"❌ TRELLIS setup failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_3d_from_multiview(trellis_pipeline, image_paths, output_dir, seed=42):
    """Generate 3D asset from multi-view images using TRELLIS"""
    print("🎮 Generating 3D asset from multi-view images...")
    
    try:
        # Load multi-view images
        images = []
        for path in image_paths:
            if os.path.exists(path):
                img = Image.open(path).convert("RGB")
                images.append(img)
                print(f"  📷 Loaded: {os.path.basename(path)}")
            else:
                print(f"  ⚠️  Warning: Image not found: {path}")
        
        if not images:
            print("❌ No images loaded for 3D generation")
            return None
        
        print(f"📊 Processing {len(images)} images for 3D generation")
        
        # Clear GPU memory before generation
        torch.cuda.empty_cache()
        
        # Generate 3D using TRELLIS multi-image pipeline
        print("🎯 Running TRELLIS multi-image 3D generation...")
        trellis_start_time = time.time()
        outputs = trellis_pipeline.run_multi_image(
            images,
            seed=seed,
            formats=["gaussian"],  # Generate only Gaussian splatting format
            sparse_structure_sampler_params={
                "steps": 25,  # Increased for much better quality
                "cfg_strength": 6.0,  # Higher for better prompt adherence
                "cfg_interval": [0.1, 1.0],  # Better color consistency
                "rescale_t": 2.0,  # More stable generation
            },
            slat_sampler_params={
                "steps": 25,  # Increased for much better quality
                "cfg_strength": 2.5,  # Higher for better color accuracy
                "cfg_interval": [0.1, 1.0],  # Better color consistency
                "rescale_t": 2.0,  # More stable generation
            },
        )
        trellis_generation_time = time.time() - trellis_start_time
        print(f"⏱️  3D asset generation time: {trellis_generation_time:.2f} seconds")
        
        # Save generated 3D assets
        saved_files = []
        
        # Save Gaussian splatting PLY
        if "gaussian" in outputs and outputs["gaussian"]:
            gaussian = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
            ply_path = os.path.join(output_dir, "multiview_3d_gaussian.ply")
            gaussian.save_ply(ply_path)
            saved_files.append(ply_path)
            print(f"✅ Gaussian splatting saved: {ply_path}")
        
        print(f"✅ 3D generation completed - {len(saved_files)} files saved")
        return saved_files, trellis_generation_time
        
    except Exception as e:
        print(f"❌ 3D generation failed: {e}")
        import traceback
        traceback.print_exc()
        return None, 0.0

def main():
    """Main pipeline function"""
    # Use configuration variables from the top of the script
    prompt = PROMPT
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_DIR)
    seed = SEED if SEED is not None else random.randint(0, 2**32 - 1)
    clean_cache = CLEAN_CACHE
    skip_3d = SKIP_3D
    
    print("🎯 Multi-View 3D Generation Pipeline")
    print("=" * 50)
    print(f"📝 Prompt: {prompt}")
    print(f"📁 Output: {output_dir}")
    print(f"🎲 Seed: {seed}")
    print("=" * 50)
    
    # Clean cache if requested
    if clean_cache:
        cleanup_flux_cache()
    
    # Create output directory (will overwrite existing files)
    os.makedirs(output_dir, exist_ok=True)
    
    start_time = time.time()
    
    try:
        # Step 1: Setup MV-Adapter
        print("\n🔄 Step 1: Setting up MV-Adapter...")
        mv_pipeline = setup_mv_adapter()
        
        if mv_pipeline is None:
            print("❌ Failed to setup MV-Adapter. Exiting.")
            return
        
        # Step 2: Generate multi-view images
        print("\n🔄 Step 2: Generating multi-view images...")
        multiview_dir = os.path.join(output_dir, "multiview_images")
        image_paths, image_generation_time = generate_multiview_images(mv_pipeline, prompt, multiview_dir, seed)
        
        if not image_paths:
            print("❌ Failed to generate multi-view images. Exiting.")
            return
        
        # Clear GPU memory
        torch.cuda.empty_cache()
        
        if skip_3d:
            print("\n✅ Pipeline completed (3D generation skipped)")
            print(f"📷 Multi-view images saved in: {multiview_dir}")
            return
        
        # Step 3: Setup TRELLIS
        print("\n🔄 Step 3: Setting up TRELLIS...")
        trellis_pipeline = setup_trellis()
        
        if trellis_pipeline is None:
            print("❌ Failed to setup TRELLIS. Exiting.")
            return
        
        # Step 4: Generate 3D asset
        print("\n🔄 Step 4: Generating 3D asset...")
        output_files, trellis_generation_time = generate_3d_from_multiview(trellis_pipeline, image_paths, output_dir, seed)
        
        if output_files:
            total_time = time.time() - start_time
            print("\n🎯 Pipeline completed successfully!")
            print("=" * 50)
            print("📊 RESULTS:")
            print(f"📷 Multi-view images: {len(image_paths)} images in {multiview_dir}")
            print(f"🎮 3D assets: {len(output_files)} files")
            for file_path in output_files:
                print(f"  • {file_path}")
            print("\n⏱️  TIMING BREAKDOWN:")
            print(f"  🖼️  Image generation: {image_generation_time:.2f} seconds")
            print(f"  🎮 3D asset generation: {trellis_generation_time:.2f} seconds")
            print(f"  📊 Total pipeline time: {total_time:.2f} seconds")
            print("=" * 50)
        else:
            print("❌ Pipeline failed at 3D generation step")
    
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

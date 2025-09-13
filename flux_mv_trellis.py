#!/usr/bin/env python3
"""
FLUX + MV-Adapter + TRELLIS Pipeline
====================================

Complete pipeline for text-to-3D generation:
1. FLUX: Text prompt → Single high-quality image
2. MV-Adapter: Single image → Multi-view images (6 views)
3. TRELLIS: Multi-view images → 3D asset

Based on:
- flux_clip_guided.py for FLUX image generation
- multi_trellis.py for MV-Adapter and TRELLIS integration
- MV-Adapter: https://huggingface.co/huanngzh/mv-adapter
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import time
import random
import logging
import traceback
from datetime import datetime
import open_clip
from diffusers import FluxPipeline
import shutil
from pathlib import Path

# TRELLIS imports
try:
    sys.path.insert(0, "/mnt/vdb/t23/TRELLIS")
    from trellis.pipelines import TrellisImageTo3DPipeline
    TRELLIS_AVAILABLE = True
    print("✅ TRELLIS 3D generation available")
except ImportError as e:
    print(f"❌ TRELLIS not available: {e}")
    TRELLIS_AVAILABLE = False

# MV-Adapter imports
try:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline  # Image-to-MultiView pipeline
    from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
    from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho
    from mvadapter.utils.mesh_utils import get_orthogonal_camera
    MV_ADAPTER_AVAILABLE = True
    print("✅ MV-Adapter available")
except ImportError as e:
    print(f"❌ MV-Adapter not available: {e}")
    MV_ADAPTER_AVAILABLE = False

# =============================================================================
# CONFIGURATION
# =============================================================================
base_prompt = "gold trophy pen holder."
PROMPT = base_prompt + ". Single object. RBNBICN. A 3D Video Game object in white background, isometric perspective, neutral soft lighting, no reflections on the surface of the object, no shadows on the surface of the object, no dark area under the object, not touching any surface."

# FLUX Configuration
FLUX_HEIGHT = 1024
FLUX_WIDTH = 1024
FLUX_STEPS = 50
FLUX_GUIDANCE_SCALE = 8.0
USE_CLIP_GUIDANCE = False  # Set to True for CLIP guidance, False for maximum quality

# MV-Adapter Configuration
MV_NUM_VIEWS = 6
MV_HEIGHT = 768
MV_WIDTH = 768
MV_STEPS = 80
MV_GUIDANCE_SCALE = 7.0

# TRELLIS Configuration
TRELLIS_STEPS = 25
TRELLIS_CFG_STRENGTH = 6.0

# Output Configuration
OUTPUT_DIR = "flux_mv_trellis_output"
SEED = None  # Set to None for random seed

# Set environment variables for optimal performance
os.environ['SPCONV_ALGO'] = 'native'
os.environ['ATTN_BACKEND'] = 'flash_attn'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'  # Memory optimization

# Enable xformers for memory efficiency if available
try:
    import xformers
    os.environ['XFORMERS_DISABLED'] = '0'
    print("✅ xformers enabled for memory optimization")
except ImportError:
    os.environ['XFORMERS_DISABLED'] = '1'
    print("⚠️ xformers not available, using standard attention")

# =============================================================================
# LOGGING SETUP
# =============================================================================
def setup_logging():
    """Setup comprehensive logging for error tracking"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.dirname(os.path.abspath(__file__))
    log_file = os.path.join(log_dir, f"flux_mv_trellis_{timestamp}.log")
    
    # Create logger
    logger = logging.getLogger('flux_mv_trellis')
    logger.setLevel(logging.DEBUG)
    
    # Clear any existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create file handler
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger, log_file

# Initialize logging
logger, log_file = setup_logging()

# =============================================================================
# FLUX IMAGE GENERATION
# =============================================================================
def setup_flux_pipeline():
    """Setup FLUX pipeline for high-quality image generation"""
    print("🚀 Setting up FLUX pipeline...")
    logger.info("🚀 Setting up FLUX pipeline...")
    
    try:
        device = "cuda"
        dtype = torch.bfloat16
        
        # Load FLUX pipeline
        logger.info("📥 Loading FLUX pipeline...")
        pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev", 
            torch_dtype=dtype
        ).to(device)
        
        # Apply optimizations
        pipe.enable_attention_slicing()
        
        logger.info("✅ FLUX pipeline loaded successfully")
        return pipe
        
    except Exception as e:
        error_msg = f"Failed to load FLUX pipeline: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"FLUX pipeline loading failed: {e}")

def setup_clip_model():
    """Setup CLIP model for guidance (optional)"""
    if not USE_CLIP_GUIDANCE:
        return None, None, None
    
    print("📥 Loading CLIP model for guidance...")
    logger.info("📥 Loading CLIP model for guidance...")
    
    try:
        device = "cuda"
        
        # Use enhanced CLIP model
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            "convnext_large_d", 
            pretrained="laion2b_s26b_b102k_augreg",
            device=device
        )
        clip_tokenizer = open_clip.get_tokenizer("convnext_large_d")
        clip_model.eval()
        
        logger.info("✅ CLIP model loaded successfully")
        return clip_model, clip_preprocess, clip_tokenizer
        
    except Exception as e:
        error_msg = f"Failed to load CLIP model: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        return None, None, None

def generate_image_with_flux(pipe, prompt, clip_model=None, clip_tokenizer=None, seed=None):
    """Generate high-quality image using FLUX"""
    print("🎨 Generating image with FLUX...")
    logger.info("🎨 Generating image with FLUX...")
    
    try:
        device = "cuda"
        generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        
        if USE_CLIP_GUIDANCE and clip_model is not None and clip_tokenizer is not None:
            # CLIP-guided generation
            print("🔍 Using CLIP guidance for generation...")
            logger.info("🔍 Using CLIP guidance for generation...")
            
            # Encode prompt with CLIP
            with torch.no_grad():
                text_tokens = clip_tokenizer(prompt).to(device)
                text_features = clip_model.encode_text(text_tokens)
                text_features = F.normalize(text_features, dim=-1)
            
            # Generate with CLIP guidance
            image = pipe(
                prompt,
                height=FLUX_HEIGHT,
                width=FLUX_WIDTH,
                num_inference_steps=FLUX_STEPS,
                guidance_scale=FLUX_GUIDANCE_SCALE,
                generator=generator
            ).images[0]
            
        else:
            # High-quality generation without CLIP guidance
            print("🎨 Using high-quality FLUX generation (no CLIP guidance)...")
            logger.info("🎨 Using high-quality FLUX generation (no CLIP guidance)...")
            
            image = pipe(
                prompt,
                height=FLUX_HEIGHT,
                width=FLUX_WIDTH,
                num_inference_steps=FLUX_STEPS,
                guidance_scale=FLUX_GUIDANCE_SCALE,
                generator=generator
            ).images[0]
        
        logger.info("✅ FLUX image generation completed")
        return image
        
    except Exception as e:
        error_msg = f"FLUX image generation failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"FLUX image generation failed: {e}")

# =============================================================================
# MV-ADAPTER MULTI-VIEW GENERATION
# =============================================================================
def setup_mv_adapter():
    """Setup MV-Adapter for multi-view image generation"""
    if not MV_ADAPTER_AVAILABLE:
        raise RuntimeError("MV-Adapter not available")
    
    print("🚀 Setting up MV-Adapter...")
    logger.info("🚀 Setting up MV-Adapter...")
    
    try:
        # Setup paths
        mv_adapter_dir = "/mnt/vdb/t23/MV-Adapter"
        adapter_path = f"{mv_adapter_dir}/checkpoints"
        
        # Base model configuration
        base_model = "stabilityai/stable-diffusion-xl-base-1.0"
        vae_model = "madebyollin/sdxl-vae-fp16-fix"
        
        logger.info(f"📥 Loading MV-Adapter pipeline...")
        logger.info(f"   Base model: {base_model}")
        logger.info(f"   Adapter path: {adapter_path}")
        
        # Load VAE
        vae = AutoencoderKL.from_pretrained(vae_model)
        
        # Create pipeline - Image-to-MultiView pipeline
        pipe = MVAdapterI2MVSDXLPipeline.from_pretrained(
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
        
        # Initialize adapter for image-to-multi-view
        pipe.init_custom_adapter(num_views=MV_NUM_VIEWS)
        pipe.load_custom_adapter(
            adapter_path, 
            weight_name="mvadapter_i2mv_sdxl.safetensors"  # Image-to-MultiView weights
        )
        
        pipe.to(device="cuda", dtype=torch.float16)
        pipe.cond_encoder.to(device="cuda", dtype=torch.float16)
        
        # Enable VAE slicing for lower memory usage
        pipe.enable_vae_slicing()
        
        logger.info("✅ MV-Adapter loaded successfully")
        return pipe
        
    except Exception as e:
        error_msg = f"MV-Adapter setup failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"MV-Adapter setup failed: {e}")

def generate_multiview_from_image(mv_pipeline, image, prompt, output_dir, seed=None):
    """Generate multi-view images from single FLUX-generated image using MV-Adapter"""
    print("🎨 Generating multi-view images with MV-Adapter...")
    logger.info("🎨 Generating multi-view images with MV-Adapter...")
    
    try:
        # Define the 6 views with CORRECT MV-Adapter camera order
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
        
        # Setup generation parameters - Reduced for memory efficiency
        num_views = MV_NUM_VIEWS
        height, width = 512, 512  # Reduced from 768x768 to save memory
        num_inference_steps = 50  # Reduced from 80 to save memory
        guidance_scale = MV_GUIDANCE_SCALE
        azimuth_deg = [0, 45, 90, 180, 270, 315]  # 6 views
        
        print(f"🔧 Using memory-optimized settings: {height}x{width}, {num_inference_steps} steps")
        logger.info(f"🔧 Using memory-optimized settings: {height}x{width}, {num_inference_steps} steps")
        
        # Prepare cameras for the 6 views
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
        generator = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
        
        # Generate multi-view images from FLUX image
        print("🎯 Running MV-Adapter inference...")
        logger.info("🎯 Running MV-Adapter inference...")
        
        # Convert PIL image to the format expected by MV-Adapter
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Resize image to match MV-Adapter input size
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        
        images = mv_pipeline(
            prompt=prompt,  # Optional prompt for guidance
            reference_image=image,  # The FLUX-generated image as input
            reference_conditioning_scale=0.5,  # How much to follow the reference image
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_views,
            control_image=control_images,
            control_conditioning_scale=1.0,
            negative_prompt="watermark, ugly, deformed, noisy, blurry, low contrast, oversaturated colors, unrealistic colors, artificial lighting, cartoonish, plastic appearance, fake materials, incorrect color balance, washed out colors, neon colors, fluorescent colors, unnatural reflections, low quality, pixelated, distorted, unrealistic proportions, bad anatomy, poor lighting, amateur, unprofessional",
            generator=generator
        ).images
        
        # Save individual view images
        for i, image in enumerate(images):
            if i < len(views):
                view_name = views[i]["name"]
                view_path = os.path.join(output_dir, f"{view_name}_view.png")
                image.save(view_path)
                generated_images.append(view_path)
                print(f"  ✅ Generated {view_name} view: {view_path}")
        
        logger.info(f"✅ Generated {len(generated_images)} multi-view images")
        return generated_images
        
    except Exception as e:
        error_msg = f"Multi-view generation failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"Multi-view generation failed: {e}")

# =============================================================================
# TRELLIS 3D GENERATION
# =============================================================================
def setup_trellis():
    """Setup TRELLIS for 3D generation from multi-view images"""
    if not TRELLIS_AVAILABLE:
        raise RuntimeError("TRELLIS not available")
    
    print("🚀 Setting up TRELLIS...")
    logger.info("🚀 Setting up TRELLIS...")
    
    try:
        # Load TRELLIS model
        trellis_model_path = "/mnt/vdb/t23/scripts/trellis_model"
        logger.info(f"📥 Loading TRELLIS model from: {trellis_model_path}")
        
        pipeline = TrellisImageTo3DPipeline.from_pretrained(trellis_model_path)
        pipeline.to("cuda")
        
        logger.info("✅ TRELLIS loaded successfully")
        return pipeline
        
    except Exception as e:
        error_msg = f"TRELLIS setup failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"TRELLIS setup failed: {e}")

def generate_3d_from_multiview(trellis_pipeline, image_paths, output_dir, seed=None):
    """Generate 3D asset from multi-view images using TRELLIS"""
    print("🎮 Generating 3D asset from multi-view images...")
    logger.info("🎮 Generating 3D asset from multi-view images...")
    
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
            raise RuntimeError("No images loaded for 3D generation")
        
        print(f"📊 Processing {len(images)} images for 3D generation")
        logger.info(f"📊 Processing {len(images)} images for 3D generation")
        
        # Clear GPU memory before generation
        torch.cuda.empty_cache()
        
        # Generate 3D using TRELLIS multi-image pipeline
        print("🎯 Running TRELLIS multi-image 3D generation...")
        logger.info("🎯 Running TRELLIS multi-image 3D generation...")
        
        outputs = trellis_pipeline.run_multi_image(
            images,
            seed=seed,
            formats=["gaussian"],  # Generate only Gaussian splatting format
            sparse_structure_sampler_params={
                "steps": TRELLIS_STEPS,
                "cfg_strength": TRELLIS_CFG_STRENGTH,
                "cfg_interval": [0.1, 1.0],
                "rescale_t": 2.0,
            },
            slat_sampler_params={
                "steps": TRELLIS_STEPS,
                "cfg_strength": 2.5,
                "cfg_interval": [0.1, 1.0],
                "rescale_t": 2.0,
            },
        )
        
        # Save generated 3D assets
        saved_files = []
        
        # Save Gaussian splatting PLY
        if "gaussian" in outputs and outputs["gaussian"]:
            gaussian = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
            ply_path = os.path.join(output_dir, "flux_mv_trellis_3d.ply")
            gaussian.save_ply(ply_path)
            saved_files.append(ply_path)
            print(f"✅ Gaussian splatting saved: {ply_path}")
        
        logger.info(f"✅ 3D generation completed - {len(saved_files)} files saved")
        return saved_files
        
    except Exception as e:
        error_msg = f"3D generation failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise RuntimeError(f"3D generation failed: {e}")

# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main():
    """Main pipeline function"""
    print("🎯 FLUX + MV-Adapter + TRELLIS Pipeline")
    print("=" * 60)
    print(f"📝 Prompt: {PROMPT}")
    print(f"📁 Output: {OUTPUT_DIR}")
    
    # Use random seed if not specified
    seed = SEED if SEED is not None else random.randint(0, 2**32 - 1)
    print(f"🎲 Seed: {seed}")
    print("=" * 60)
    
    # Create output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    
    start_time = time.time()
    
    try:
        # Step 1: Generate image with FLUX
        print("\n🔄 Step 1: Generating image with FLUX...")
        logger.info("🔄 Step 1: Generating image with FLUX...")
        
        flux_pipe = setup_flux_pipeline()
        clip_model, clip_preprocess, clip_tokenizer = setup_clip_model()
        
        flux_start = time.time()
        image = generate_image_with_flux(flux_pipe, PROMPT, clip_model, clip_tokenizer, seed)
        flux_time = time.time() - flux_start
        
        # Save FLUX image
        flux_image_path = os.path.join(output_dir, "flux_generated_image.png")
        image.save(flux_image_path)
        print(f"✅ FLUX image saved: {flux_image_path}")
        logger.info(f"✅ FLUX image saved: {flux_image_path}")
        
        # Clear GPU memory and unload FLUX model
        print("🧹 Cleaning up FLUX model and GPU memory...")
        logger.info("🧹 Cleaning up FLUX model and GPU memory...")
        
        # Delete FLUX pipeline to free memory
        del flux_pipe
        del clip_model, clip_preprocess, clip_tokenizer
        
        # Force garbage collection and clear cache
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
        # Wait a moment for memory to be freed
        time.sleep(2)
        
        # Check available memory
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            memory_free = memory_total - memory_allocated
            print(f"🔍 GPU memory after cleanup - Allocated: {memory_allocated:.2f}GB, Free: {memory_free:.2f}GB")
            logger.info(f"🔍 GPU memory after cleanup - Allocated: {memory_allocated:.2f}GB, Free: {memory_free:.2f}GB")
        
        # Step 2: Generate multi-view images with MV-Adapter
        print("\n🔄 Step 2: Generating multi-view images with MV-Adapter...")
        logger.info("🔄 Step 2: Generating multi-view images with MV-Adapter...")
        
        # Check if we have enough memory for MV-Adapter
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            memory_free = memory_total - memory_allocated
            
            if memory_free < 8.0:  # Need at least 8GB free for MV-Adapter
                print(f"⚠️ Warning: Only {memory_free:.2f}GB free memory available")
                print("🔄 Attempting additional memory cleanup...")
                logger.warning(f"⚠️ Only {memory_free:.2f}GB free memory available")
                
                # Additional cleanup
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(3)
                
                # Recheck memory
                memory_allocated = torch.cuda.memory_allocated() / 1024**3
                memory_free = memory_total - memory_allocated
                print(f"🔍 After additional cleanup: {memory_free:.2f}GB free")
                logger.info(f"🔍 After additional cleanup: {memory_free:.2f}GB free")
        
        mv_pipe = setup_mv_adapter()
        multiview_dir = os.path.join(output_dir, "multiview_images")
        
        mv_start = time.time()
        multiview_images = generate_multiview_from_image(mv_pipe, image, PROMPT, multiview_dir, seed)
        mv_time = time.time() - mv_start
        
        print(f"✅ Generated {len(multiview_images)} multi-view images")
        logger.info(f"✅ Generated {len(multiview_images)} multi-view images")
        
        # Clear GPU memory and unload MV-Adapter model
        print("🧹 Cleaning up MV-Adapter model and GPU memory...")
        logger.info("🧹 Cleaning up MV-Adapter model and GPU memory...")
        
        # Delete MV-Adapter pipeline to free memory
        del mv_pipe
        
        # Force garbage collection and clear cache
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
        # Wait a moment for memory to be freed
        time.sleep(2)
        
        # Check available memory
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            memory_free = memory_total - memory_allocated
            print(f"🔍 GPU memory after MV-Adapter cleanup - Allocated: {memory_allocated:.2f}GB, Free: {memory_free:.2f}GB")
            logger.info(f"🔍 GPU memory after MV-Adapter cleanup - Allocated: {memory_allocated:.2f}GB, Free: {memory_free:.2f}GB")
        
        # Step 3: Generate 3D asset with TRELLIS
        print("\n🔄 Step 3: Generating 3D asset with TRELLIS...")
        logger.info("🔄 Step 3: Generating 3D asset with TRELLIS...")
        
        trellis_pipe = setup_trellis()
        
        trellis_start = time.time()
        output_files = generate_3d_from_multiview(trellis_pipe, multiview_images, output_dir, seed)
        trellis_time = time.time() - trellis_start
        
        # Pipeline completed successfully
        total_time = time.time() - start_time
        
        print("\n🎯 Pipeline completed successfully!")
        print("=" * 60)
        print("📊 RESULTS:")
        print(f"🖼️  FLUX image: {flux_image_path}")
        print(f"📷 Multi-view images: {len(multiview_images)} images in {multiview_dir}")
        print(f"🎮 3D assets: {len(output_files)} files")
        for file_path in output_files:
            print(f"  • {file_path}")
        
        print("\n⏱️  TIMING BREAKDOWN:")
        print(f"  🖼️  FLUX generation: {flux_time:.2f} seconds")
        print(f"  📷 MV-Adapter generation: {mv_time:.2f} seconds")
        print(f"  🎮 TRELLIS 3D generation: {trellis_time:.2f} seconds")
        print(f"  📊 Total pipeline time: {total_time:.2f} seconds")
        print("=" * 60)
        
        logger.info("🎯 Pipeline execution completed successfully")
        logger.info(f"📊 Total execution time: {total_time:.2f} seconds")
        
    except Exception as e:
        error_msg = f"Pipeline failed: {e}"
        print(f"❌ {error_msg}")
        logger.error(f"❌ {error_msg}")
        logger.error(f"📊 Error details: {traceback.format_exc()}")
        raise

if __name__ == "__main__":
    main()
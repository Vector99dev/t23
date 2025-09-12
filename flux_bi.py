# ===============================================
# FLUX + BiRefNet + TRELLIS 3D Generation Pipeline
# ===============================================

from diffusers import DiffusionPipeline
from transformers import AutoModelForImageSegmentation
import torch
import cv2
import numpy as np
from PIL import Image
import time

# TRELLIS imports for 3D generation
import sys
import os

base_prompt ="cybernetic shotgun, neon lights, mechanical stock"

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

# Enhanced 3D generation with depth estimation
def generate_enhanced_3d(image_path, output_path):
    """Generate high-quality 3D assets using depth estimation and mesh generation"""
    try:
        import numpy as np
        from PIL import Image
        import open3d as o3d
        import cv2
        
        # Load the RGBA image
        img = Image.open(image_path).convert("RGBA")
        width, height = img.size
        
        # Extract RGB and alpha channels
        img_rgb = np.array(img.convert("RGB"))
        img_alpha = np.array(img)[:, :, 3]
        
        # Create a more sophisticated depth map
        # Use edge detection to enhance depth estimation
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Combine alpha and edge information for depth
        alpha_norm = img_alpha.astype(np.float32) / 255.0
        edge_norm = edges.astype(np.float32) / 255.0
        
        # Create depth map with better 3D structure
        depth_map = alpha_norm * 0.7 + (1.0 - edge_norm) * 0.3
        depth_map = np.power(depth_map, 1.5)  # Non-linear depth mapping
        
        # Apply Gaussian blur for smoother depth transitions
        depth_map = cv2.GaussianBlur(depth_map, (5, 5), 1.0)
        
        # Generate 3D points with better sampling
        points_3d = []
        colors = []
        scales = []
        rotations = []
        normals = []
        
        # Adaptive sampling based on image complexity
        sample_rate = 2  # Higher resolution sampling
        alpha_threshold = 0.05
        
        for y in range(0, height, sample_rate):
            for x in range(0, width, sample_rate):
                if img_alpha[y, x] > alpha_threshold * 255:
                    # Convert 2D to 3D coordinates with better normalization
                    x_norm = (x / width) * 2 - 1
                    y_norm = (y / height) * 2 - 1
                    z_norm = depth_map[y, x] * 2 - 1
                    
                    points_3d.append([x_norm, y_norm, z_norm])
                    
                    # Color from RGB
                    r, g, b = img_rgb[y, x]
                    colors.append([r/255.0, g/255.0, b/255.0])
                    
                    # Scale based on depth and local gradient
                    local_gradient = np.sqrt(np.sum(np.gradient(depth_map[max(0,y-1):min(height,y+2), max(0,x-1):min(width,x+2)])))
                    scale = 0.05 + (1.0 - depth_map[y, x]) * 0.15 + local_gradient * 0.1
                    scales.append([scale, scale, scale])
                    
                    # Calculate normal from depth gradient
                    if y > 0 and y < height-1 and x > 0 and x < width-1:
                        dz_dx = depth_map[y, x+1] - depth_map[y, x-1]
                        dz_dy = depth_map[y+1, x] - depth_map[y-1, x]
                        normal = np.array([-dz_dx, -dz_dy, 1.0])
                        normal = normal / np.linalg.norm(normal)
                    else:
                        normal = np.array([0, 0, 1])
                    
                    normals.append(normal)
                    
                    # Rotation based on normal
                    rotation = np.array([0, 0, 0, 1])  # Identity quaternion
                    rotations.append(rotation)
        
        # Convert to numpy arrays
        points_3d = np.array(points_3d)
        colors = np.array(colors)
        scales = np.array(scales)
        rotations = np.array(rotations)
        normals = np.array(normals)
        
        # Create enhanced Gaussian splatting PLY file
        with open(f"{output_path}.ply", "w") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points_3d)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("property uchar alpha\n")
            f.write("property float scale_0\n")
            f.write("property float scale_1\n")
            f.write("property float scale_2\n")
            f.write("property float rot_0\n")
            f.write("property float rot_1\n")
            f.write("property float rot_2\n")
            f.write("property float rot_3\n")
            f.write("end_header\n")
            
            # Write enhanced Gaussian splat data
            for i in range(len(points_3d)):
                x, y, z = points_3d[i]
                r, g, b = colors[i] * 255
                scale_0, scale_1, scale_2 = scales[i]
                rot_0, rot_1, rot_2, rot_3 = rotations[i]
                nx, ny, nz = normals[i]
                
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {nx:.6f} {ny:.6f} {nz:.6f} ")
                f.write(f"{int(r)} {int(g)} {int(b)} 255 ")
                f.write(f"{scale_0:.6f} {scale_1:.6f} {scale_2:.6f} ")
                f.write(f"{rot_0:.6f} {rot_1:.6f} {rot_2:.6f} {rot_3:.6f}\n")
        
        # Create high-quality mesh using Open3D
        if len(points_3d) > 0:
            # Create point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_3d)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            pcd.normals = o3d.utility.Vector3dVector(normals)
            
            # Create mesh using Poisson reconstruction with better parameters
            try:
                mesh, _ = pcd.create_mesh_poisson(depth=10, width=0, scale=1.1, linear_fit=False)
                
                # Clean up the mesh
                mesh.remove_degenerate_triangles()
                mesh.remove_duplicated_triangles()
                mesh.remove_duplicated_vertices()
                mesh.remove_non_manifold_edges()
                
                # Save mesh files
                o3d.io.write_triangle_mesh(f"{output_path}.obj", mesh)
                o3d.io.write_triangle_mesh(f"{output_path}.glb", mesh)
                
                print(f"✅ Enhanced mesh saved: {output_path}.obj, {output_path}.glb")
            except Exception as e:
                print(f"⚠️  Mesh generation failed: {e}, saving point cloud instead")
                o3d.io.write_point_cloud(f"{output_path}.pcd", pcd)
        
        return True, f"Enhanced 3D generation completed with {len(points_3d)} points"
        
    except Exception as e:
        return False, f"Enhanced 3D generation failed: {e}"

# Real TRELLIS 3D generation
def generate_trellis_3d(image_path, output_path, pipeline):
    """Generate 3D assets using TRELLIS"""
    try:
        from PIL import Image
        
        # Load the background-removed image
        image = Image.open(image_path).convert("RGB")
        
        # Generate 3D assets using TRELLIS (high quality)
        import torch
        torch.cuda.empty_cache()  # Clear GPU memory before generation
        
        # Resize image to higher resolution for better quality
        if max(image.size) < 1024:
            ratio = 1024 / max(image.size)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            print(f"Upscaling image from {image.size} to {new_size} for higher quality")
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        outputs = pipeline.run(
            image, 
            seed=42,
            formats=["gaussian"],  # Only generate Gaussian splatting
            preprocess_image=True,
            sparse_structure_sampler_params={
                "steps": 25,  # Increased for higher quality
                "cfg_strength": 6.0,  # Increased for better guidance
                "cfg_interval": [0.3, 1.0],  # Better guidance range
                "rescale_t": 3.0,  # Better temporal scaling
            },
            slat_sampler_params={
                "steps": 25,  # Increased for higher quality
                "cfg_strength": 2.5,  # Increased for better guidance
                "cfg_interval": [0.3, 1.0],  # Better guidance range
                "rescale_t": 3.0,  # Better temporal scaling
            },
        )
        
        # Save Gaussian splatting PLY (only output as requested)
        if "gaussian" in outputs:
            gaussian = outputs["gaussian"][0]
            gaussian.save_ply(f"{output_path}.ply")
            print(f"✅ Gaussian splatting PLY saved: {output_path}.ply")
        
        return True, "TRELLIS 3D generation completed successfully"
        
    except Exception as e:
        return False, f"TRELLIS 3D generation failed: {e}"

# ----------------------------
# 1️⃣ Setup FLUX
# ----------------------------
flux_model_name = "black-forest-labs/FLUX.1-dev"
flux_pipe = DiffusionPipeline.from_pretrained(
    flux_model_name,
    torch_dtype=torch.float16
).to("cuda")
# flux_pipe.enable_xformers_memory_efficient_attention()  # Commented out due to xformers compatibility
# Using default attention instead

# ----------------------------
# 2️⃣ Setup Optimized BiRefNet for background removal
# ----------------------------
from torchvision import transforms
import torch.nn.functional as F

# Try optimized REMBG with GPU acceleration first
try:
    from rembg import remove, new_session
    import onnxruntime as ort
    
    # Check for GPU acceleration in ONNX Runtime
    providers = ort.get_available_providers()
    print(f"Available ONNX providers: {providers}")
    
    if 'CUDAExecutionProvider' in providers:
        # Use U2Net with GPU acceleration (more memory efficient than BiRefNet)
        try:
            bg_session = new_session('u2net')
            print("Using U2Net with GPU acceleration (memory optimized)")
            bg_model = 'u2net'
        except:
            # Fallback to ISNet
            bg_session = new_session('isnet-general-use')
            print("Using ISNet with GPU acceleration")
            bg_model = 'isnet'
    else:
        # CPU fallback
        bg_session = new_session('u2net')
        print("Using U2Net (CPU fallback)")
        bg_model = 'u2net'
    
    use_rembg_optimized = True
    
except Exception as e:
    print(f"Background removal setup failed: {e}")
    use_rembg_optimized = False

# ----------------------------
# 3️⃣ Setup TRELLIS 3D generation
# ----------------------------
# Initialize variables
trellis_pipeline = None
use_trellis_3d = False

if TRELLIS_AVAILABLE:
    try:
        # Load TRELLIS image-to-3D pipeline
        print("Loading TRELLIS-image-large model...")
        trellis_pipeline = TrellisImageTo3DPipeline.from_pretrained("./trellis_model")
        print(f"DEBUG: Pipeline loaded, type: {type(trellis_pipeline)}")
        trellis_pipeline.to("cuda")  # Don't reassign, just call the method
        print(f"DEBUG: Pipeline moved to CUDA, type: {type(trellis_pipeline)}")
        print("✅ TRELLIS-image-large loaded successfully")
        use_trellis_3d = True
        print(f"DEBUG: use_trellis_3d = {use_trellis_3d}, trellis_pipeline = {trellis_pipeline is not None}")
    except Exception as e:
        import traceback
        print(f"❌ TRELLIS setup failed: {e}")
        print(f"Full error: {traceback.format_exc()}")
        trellis_pipeline = None
        use_trellis_3d = False
else:
    use_trellis_3d = False
    print("❌ TRELLIS not available")

# ----------------------------
# 4️⃣ Prompt & generation parameters
# ----------------------------
prompt = base_prompt + "." + "full object clearly visible, well-lit, sharp focus, high detail textures, plain or neutral background, consistent lighting, multiple angles possible, realistic shadows, no occlusion, minimal clutter, photorealistic style."
height, width = 512, 512
num_steps = 25

# Generate random seed for each run
import random
random_seed = random.randint(0, 2**32 - 1)
print(f"🎲 Using random seed: {random_seed}")

# Use fixed filename to overwrite each time
output_prefix = "flux_trellis_3d"

# Fixed parameters for consistent quality
guidance_scale = 7.5
num_steps = 25

generator = torch.Generator(device="cuda").manual_seed(random_seed)

# ----------------------------
# 5️⃣ Generate image with FLUX
# ----------------------------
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
print(f"FLUX generation done in {flux_time - start_time:.2f} seconds")

# Clear GPU memory after FLUX generation
import torch
torch.cuda.empty_cache()

# ----------------------------
# 6️⃣ Convert FLUX output to numpy for BiRefNet
# ----------------------------
flux_image_rgb = np.array(flux_image)
flux_image_rgb = cv2.resize(flux_image_rgb, (512, 512))

# ----------------------------
# 7️⃣ Run GPU-optimized background removal
# ----------------------------
if use_rembg_optimized:
    # GPU-optimized REMBG processing
    flux_pil = Image.fromarray(flux_image_rgb)
    
    # Remove background with GPU acceleration
    rgba_result = remove(flux_pil, session=bg_session)
    rgba_image = np.array(rgba_result)
    
else:
    # No background removal - just add alpha channel
    alpha = np.ones((flux_image_rgb.shape[0], flux_image_rgb.shape[1]), dtype=np.uint8) * 255
    b, g, r = cv2.split(flux_image_rgb)
    rgba_image = cv2.merge([b, g, r, alpha])

bg_removal_time = time.time()
print(f"Background removal done in {bg_removal_time - flux_time:.2f} seconds")

# ----------------------------
# 7️⃣ Save the background-removed image
# ----------------------------
if use_rembg_optimized:
    # Background removal returns RGBA PIL Image, save directly  
    rgba_result.save("flux_final_rgba.png")
else:
    # Use OpenCV to save
    cv2.imwrite("flux_final_rgba.png", rgba_image)

print("✅ Background-removed image saved as flux_final_rgba.png")

# ----------------------------
# 8️⃣ Generate 3D asset (Demo with trimesh)
# ----------------------------
print(f"DEBUG: use_trellis_3d = {use_trellis_3d}, trellis_pipeline = {trellis_pipeline is not None}")
print(f"DEBUG: trellis_pipeline type: {type(trellis_pipeline)}")
if use_trellis_3d and trellis_pipeline is not None:
    try:
        print("Starting 3D mesh generation...")
        
        # Use the saved background-removed image
        image_path = "flux_final_rgba.png"
        
        # Generate 3D assets using TRELLIS
        success, message = generate_trellis_3d(image_path, output_prefix, trellis_pipeline)
        
        trellis_time = time.time()
        
        if success:
            print(f"3D generation done in {trellis_time - bg_removal_time:.2f} seconds")
            print(f"✅ Gaussian splatting PLY saved as {output_prefix}.ply")
            print(f"📊 {message}")
            use_3d_generated = True
        else:
            print(f"❌ 3D generation failed: {message}")
            use_3d_generated = False
        
    except Exception as e:
        print(f"3D generation failed: {e}")
        trellis_time = bg_removal_time
        use_3d_generated = False
else:
    print("3D generation skipped - trimesh not available")
    trellis_time = bg_removal_time
    use_3d_generated = False

# ----------------------------
# 🎯 Pipeline Summary
# ----------------------------
print("\n" + "="*50)
print("🎯 FLUX + BiRefNet + TRELLIS Pipeline Complete!")
print("="*50)
print(f"📷 2D Image: flux_final_rgba.png")
if use_3d_generated:
    print(f"🎮 3D Asset Generated:")
    print(f"   • {output_prefix}.ply (Gaussian splatting)")
    print(f"⏱️  Total pipeline time: {trellis_time - start_time:.2f} seconds")
    print(f"   • FLUX generation: {flux_time - start_time:.2f}s")
    print(f"   • Background removal: {bg_removal_time - flux_time:.2f}s") 
    print(f"   • 3D generation: {trellis_time - bg_removal_time:.2f}s")
else:
    print(f"⏱️  Total pipeline time: {bg_removal_time - start_time:.2f} seconds")
    print(f"   • FLUX generation: {flux_time - start_time:.2f}s")
    print(f"   • Background removal: {bg_removal_time - flux_time:.2f}s")
print("="*50)

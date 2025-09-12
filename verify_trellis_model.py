#!/usr/bin/env python3
"""
Verify TRELLIS Model Setup
==========================
Simple script to verify that all required TRELLIS model files are present.
"""

import os
import sys
from pathlib import Path

def verify_trellis_model():
    """Verify TRELLIS model files are present and properly structured."""
    
    print("🔍 Verifying TRELLIS Model Setup...")
    print("=" * 50)
    
    # Get script directory
    script_dir = Path(__file__).parent
    trellis_model_dir = script_dir / "trellis_model"
    
    # Required model files
    required_files = [
        "pipeline.json",
        "slat_enc_swin8_B_64l8_fp16.json",
        "slat_enc_swin8_B_64l8_fp16.safetensors",
        "slat_flow_img_dit_L_64l8p2_fp16.json",
        "slat_flow_img_dit_L_64l8p2_fp16.safetensors",
        "slat_dec_gs_swin8_B_64l8gs32_fp16.json",
        "slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors",
        "slat_dec_mesh_swin8_B_64l8m256c_fp16.json",
        "slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors",
        "slat_dec_rf_swin8_B_64l8r16_fp16.json",
        "slat_dec_rf_swin8_B_64l8r16_fp16.safetensors",
        "ss_enc_conv3d_16l8_fp16.json",
        "ss_enc_conv3d_16l8_fp16.safetensors",
        "ss_flow_img_dit_L_16l8_fp16.json",
        "ss_flow_img_dit_L_16l8_fp16.safetensors",
        "ss_dec_conv3d_16l8_fp16.json",
        "ss_dec_conv3d_16l8_fp16.safetensors",
    ]
    
    # Check if trellis_model directory exists
    if not trellis_model_dir.exists():
        print("❌ TRELLIS model directory not found!")
        print(f"   Expected: {trellis_model_dir}")
        print("   Run: ./setup_environment.sh to download models")
        return False
    
    print(f"✅ TRELLIS model directory found: {trellis_model_dir}")
    
    # Check each required file
    missing_files = []
    total_size = 0
    
    for file_name in required_files:
        file_path = trellis_model_dir / file_name
        if file_path.exists():
            file_size = file_path.stat().st_size
            total_size += file_size
            size_mb = file_size / (1024 * 1024)
            print(f"✅ {file_name} ({size_mb:.1f} MB)")
        else:
            missing_files.append(file_name)
            print(f"❌ {file_name} (MISSING)")
    
    print("\n" + "=" * 50)
    print(f"📊 Total model size: {total_size / (1024 * 1024 * 1024):.1f} GB")
    
    if missing_files:
        print(f"\n❌ {len(missing_files)} files missing:")
        for file_name in missing_files:
            print(f"   - {file_name}")
        print("\n💡 Run setup script to download missing files:")
        print("   ./setup_environment.sh")
        return False
    else:
        print(f"\n✅ All {len(required_files)} model files present!")
        print("🎉 TRELLIS model setup is complete and ready to use!")
        return True

def check_trellis_import():
    """Check if TRELLIS can be imported properly."""
    print("\n🔍 Testing TRELLIS Import...")
    print("-" * 30)
    
    try:
        # Add TRELLIS to path
        sys.path.insert(0, "/mnt/vdb/t23/TRELLIS")
        from trellis.pipelines import TrellisImageTo3DPipeline
        print("✅ TRELLIS import successful")
        return True
    except ImportError as e:
        print(f"❌ TRELLIS import failed: {e}")
        print("💡 Make sure TRELLIS repository is cloned and submodules initialized:")
        print("   git submodule update --init --recursive")
        return False

if __name__ == "__main__":
    print("🚀 TRELLIS Model Verification Script")
    print("=====================================\n")
    
    # Verify model files
    model_ok = verify_trellis_model()
    
    # Test TRELLIS import
    import_ok = check_trellis_import()
    
    print("\n" + "=" * 50)
    if model_ok and import_ok:
        print("🎉 ALL CHECKS PASSED!")
        print("✅ TRELLIS model setup is complete and ready to use")
        print("✅ You can now run: python flux_clip_guided.py")
        sys.exit(0)
    else:
        print("❌ SOME CHECKS FAILED!")
        print("💡 Please fix the issues above before running the pipeline")
        sys.exit(1)

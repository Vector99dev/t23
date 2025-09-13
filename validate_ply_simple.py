#!/usr/bin/env python3
"""
Simple PLY validation script - just edit the variables at the top and run!
"""
import base64
import json
import requests
import time
import os

# =============================================================================
# EDIT THESE VARIABLES TO VALIDATE YOUR PLY FILE
# =============================================================================
#PLY_FILE = "/mnt/vdb/t23/scripts/flux_clip_guided_3d.ply"
#PLY_FILE = "/mnt/vdb/t23/scripts/two_mv_trellis_output/two_view_3d_gaussian.ply"
PLY_FILE = "/mnt/vdb/t23/scripts/test_output/multiview_3d_gaussian.ply"  # Your PLY file name
PROMPT = "rocky arch over canyon."  # Your prompt here

def validate_ply():
    """Validate PLY file with the configured prompt"""
    
    # Check if file exists
    if not os.path.exists(PLY_FILE):
        print(f"❌ Error: File {PLY_FILE} not found")
        return
    
    print(f"🔍 Validating: {PLY_FILE}")
    print(f"📝 Prompt: {PROMPT}")
    print()
    
    # Read and encode PLY file
    with open(PLY_FILE, 'rb') as f:
        ply_data = f.read()
    
    ply_base64 = base64.b64encode(ply_data).decode('utf-8')
    print(f"📊 File size: {len(ply_data):,} bytes")
    
    # Prepare request
    payload = {
        "prompt": PROMPT,
        "data": ply_base64,
        "compression": 0,
        "generate_single_preview": False
    }
    
    # Send validation request
    print("🚀 Sending validation request...")
    try:
        response = requests.post(
            "http://localhost:8094/validate_txt_to_3d_ply/",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=300
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Validation completed!")
            
            # Display results
            print("\n" + "="*60)
            print("📊 VALIDATION SCORES")
            print("="*60)
            print(f"🎯 Overall Score:     {result.get('score', 0):.4f}")
            print(f"🖼️  Image Quality:     {result.get('iqa', 0):.4f}")
            print(f"🎯 Alignment:         {result.get('alignment_score', 0):.4f}")
            print(f"🔍 SSIM:              {result.get('ssim', 0):.4f}")
            print(f"👁️  LPIPS:            {result.get('lpips', 0):.4f}")
            print("="*60)
            
            # Interpretation
            overall = result.get('score', 0)
            if overall > 0.75:
                print("🌟 Excellent match!")
            elif overall > 0.65:
                print("👍 Good match")
            elif overall > 0.6:
                print("⚠️  Partial match")
            else:
                print("❌ Poor match")
                
        else:
            print(f"❌ Error: HTTP {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        print("💡 Make sure the validation server is running!")

if __name__ == "__main__":
    print("🔧 PLY Validation Tool")
    print("=" * 30)
    validate_ply()

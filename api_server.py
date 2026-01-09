#!/usr/bin/env python
"""FastAPI server for MMM 272-dim text-to-motion generation
Loads models at startup for fast inference
"""

import sys
import os

# Add MMM directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import subprocess
import shutil
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# Global model instances (loaded at startup)
mmm_model = None
clip_model = None
normalization_stats = None

app = FastAPI(title="MMM 272-Dim Motion Generation API")

# Serve generated files
PUBLIC_DIR = "./output/api_public"
os.makedirs(PUBLIC_DIR, exist_ok=True)
app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    text_prompt: str = "a person walks forward"
    motion_length: int = 156  # Number of frames
    fps: int = 30  # Frames per second for BVH output

@app.on_event("startup")
def load_models():
    """Load MMM models at startup for fast inference"""
    global mmm_model, clip_model, normalization_stats
    
    print("=" * 70)
    print("🚀 Loading MMM 272-dim models at startup...")
    print("=" * 70)
    
    # Import MMM modules
    import clip
    import models.vqvae as vqvae
    import models.t2m_trans as trans
    import options.option_transformer as option_trans
    
    # Model paths
    vq_model_path = "./output/vq/2025-10-29-18-50-51_vq_272/net_last.pth"
    trans_model_path = "./output/t2m/2025-10-30-19-32-35_trans_name/net_last.pth"
    
    if not os.path.exists(vq_model_path):
        raise FileNotFoundError(f"VQ model not found: {vq_model_path}")
    if not os.path.exists(trans_model_path):
        raise FileNotFoundError(f"Transformer model not found: {trans_model_path}")
    
    # Load CLIP
    print("\n[1/4] Loading CLIP model...")
    clip_model_raw, _ = clip.load("ViT-B/32", device=torch.device('cuda'), jit=False)
    clip.model.convert_weights(clip_model_raw)
    clip_model_raw.eval()
    for p in clip_model_raw.parameters():
        p.requires_grad = False
    
    # Wrap CLIP
    class TextCLIP(torch.nn.Module):
        def __init__(self, model):
            super(TextCLIP, self).__init__()
            self.model = model
        
        def forward(self, text):
            with torch.no_grad():
                word_emb = self.model.token_embedding(text).type(self.model.dtype)
                word_emb = word_emb + self.model.positional_embedding.type(self.model.dtype)
                word_emb = word_emb.permute(1, 0, 2)
                word_emb = self.model.transformer(word_emb)
                word_emb = self.model.ln_final(word_emb).permute(1, 0, 2).float()
                enctxt = self.model.encode_text(text).float()
            return enctxt, word_emb
    
    clip_model = TextCLIP(clip_model_raw)
    print("  ✓ CLIP loaded")
    
    # Create args manually (can't use get_args_parser() as it conflicts with uvicorn's sys.argv)
    print("\n[2/4] Loading VQVAE...")
    import argparse
    
    # Manually create args namespace with model hyperparameters
    args = argparse.Namespace()
    # Set required args manually
    args.dataname = args.dataset_name = 't2m'
    args.resume_pth = vq_model_path
    args.resume_trans = trans_model_path
    # VQVAE params (from training config)
    args.nb_code = 8192  # Codebook size
    args.code_dim = 32    # Code dimension
    args.output_emb_width = 512
    args.down_t = 2
    args.stride_t = 2
    args.width = 512
    args.depth = 3
    args.dilation_growth_rate = 3
    args.quantizer = 'ema_reset'
    args.mu = 0.99
    args.quantbeta = 1.0
    # Transformer params (from training config)
    args.embed_dim_gpt = 1024  # Embedding dimension
    args.clip_dim = 512
    args.block_size = 51
    args.num_layers = 9      # Total transformer layers
    args.num_local_layer = 2  # Local layers
    args.n_head_gpt = 16      # Attention heads
    args.drop_out_rate = 0.1
    args.ff_rate = 4
    
    # Load VQVAE
    print("  Creating VQVAE model...", flush=True)
    vqvae_model = vqvae.HumanVQVAE(
        args,
        args.nb_code,
        args.code_dim,
        args.output_emb_width,
        args.down_t,
        args.stride_t,
        args.width,
        args.depth,
        args.dilation_growth_rate
    )
    print("  Loading VQVAE checkpoint...", flush=True)
    ckpt = torch.load(args.resume_pth, map_location='cpu')
    print("  Loading state dict into VQVAE...", flush=True)
    vqvae_model.load_state_dict(ckpt['net'], strict=True)
    print("  Setting VQVAE to eval mode...", flush=True)
    vqvae_model.eval()
    print("  Moving VQVAE to GPU...", flush=True)
    vqvae_model.cuda()
    print("  ✓ VQVAE loaded and on GPU")
    
    # Load Transformer
    print("\n[3/4] Loading Transformer...")
    print("  Creating Transformer model...", flush=True)
    transformer = trans.Text2Motion_Transformer(
        vqvae_model,
        num_vq=args.nb_code,
        embed_dim=args.embed_dim_gpt,
        clip_dim=args.clip_dim,
        block_size=args.block_size,
        num_layers=args.num_layers,
        num_local_layer=args.num_local_layer,
        n_head=args.n_head_gpt,
        drop_out_rate=args.drop_out_rate,
        fc_rate=args.ff_rate
    )
    print("  Loading Transformer checkpoint...", flush=True)
    ckpt = torch.load(args.resume_trans, map_location='cpu')
    print("  Loading state dict into Transformer...", flush=True)
    transformer.load_state_dict(ckpt['trans'], strict=True)
    print("  Setting Transformer to eval mode...", flush=True)
    transformer.eval()
    print("  Moving Transformer to GPU...", flush=True)
    transformer.cuda()
    print("  ✓ Transformer loaded and on GPU")
    
    # Create MMM wrapper
    print("\n  Creating MMM wrapper class...", flush=True)
    class MMM(torch.nn.Module):
        def __init__(self, vqvae, transformer):
            super().__init__()
            self.vqvae = vqvae
            self.transformer = transformer
        
        def forward(self, text, lengths):
            import clip as clip_lib
            b = len(text)
            feat_clip_text = clip_lib.tokenize(text, truncate=True).cuda()
            feat_clip_text, word_emb = clip_model(feat_clip_text)
            index_motion = self.transformer(feat_clip_text, word_emb, type="sample", m_length=lengths, rand_pos=False, if_test=False)
            
            m_token_length = torch.ceil((lengths)/4).int()
            pred_pose_all = torch.zeros((b, 196, 272)).cuda()
            for k in range(b):
                pred_pose = self.vqvae(index_motion[k:k+1, :m_token_length[k]], type='decode')
                pred_pose_all[k:k+1, :int(lengths[k].item())] = pred_pose
            return pred_pose_all
    
    print("  Instantiating MMM wrapper...", flush=True)
    mmm_model = MMM(vqvae_model, transformer)
    print("  Moving MMM to GPU...", flush=True)
    mmm_model.cuda()
    print("  ✓ MMM wrapper created and on GPU")
    
    # Load normalization stats for inference
    print("\n[4/4] Loading normalization stats for inference...")
    mean_np = np.load('./dataset/HumanML3D/mean.npy')
    std_np = np.load('./dataset/HumanML3D/std.npy')
    normalization_stats = {
        'mean': mean_np,
        'std': std_np
    }
    print(f"  ✓ Normalization stats loaded (shape: {mean_np.shape})")
    
    print("\n" + "=" * 70)
    print("✅ All models loaded and ready!")
    print("=" * 70 + "\n")


@app.post("/generate")
def generate_motion(req: GenerateRequest):
    """Generate motion from text prompt and return BVH file"""
    try:
        import time
        start_time = time.time()
        
        global mmm_model, normalization_stats
        
        if mmm_model is None:
            raise HTTPException(status_code=503, detail="Models not loaded yet")
        
        print("=" * 70)
        print(f"🎬 NEW REQUEST: Generating motion")
        print(f"   Text: '{req.text_prompt}'")
        print(f"   Length: {req.motion_length} frames")
        print(f"   FPS: {req.fps}")
        print("=" * 70)
        
        # Setup paths
        print("\n📂 Setting up paths...")
        mmm_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Create filename from text
        file_name = '_'.join(req.text_prompt.split(' ')[:5])  # First 5 words
        npy_path = f"./output/{file_name}_{req.motion_length}_272.npy"
        bvh_path = f"./output/{file_name}_{req.motion_length}.bvh"
        print(f"  ✓ Output will be: {file_name}_{req.motion_length}.bvh")
        
        # Step 1: Generate motion using pre-loaded models
        print("\n" + "─" * 70)
        print("🚀 STAGE 1: Generating motion with MMM (using cached models)...")
        print("─" * 70)
        stage1_start = time.time()
        
        print(f"  Text: '{req.text_prompt}'")
        print(f"  Length: {req.motion_length} frames")
        
        with torch.no_grad():
            pred_pose = mmm_model(
                [req.text_prompt], 
                torch.tensor([req.motion_length]).cuda()
            )
        
        print(f"  ✓ Generated motion shape: {pred_pose.shape}")
        
        # De-normalize
        pred_pose_np = pred_pose[0].detach().cpu().numpy()
        pred_pose_denorm = pred_pose_np * normalization_stats['std'] + normalization_stats['mean']
        
        # Save .npy file
        npy_full_path = os.path.join(mmm_dir, npy_path)
        np.save(npy_full_path, pred_pose_denorm[:req.motion_length])
        
        stage1_time = time.time() - stage1_start
        print(f"  ⏱️  Stage 1 took: {stage1_time:.1f} seconds")
        print(f"  ✓ Saved 272-dim motion: {npy_path}")
        
        # Check file was created
        if not os.path.exists(npy_full_path):
            raise HTTPException(status_code=500, detail=f"Failed to save .npy file: {npy_path}")
        
        file_size = os.path.getsize(npy_full_path) / 1024  # KB
        print(f"  ✓ Verified .npy file ({file_size:.1f} KB)")
        
        # Step 2: Convert to BVH
        print("\n" + "─" * 70)
        print("🔄 STAGE 2: Converting to BVH...")
        print("─" * 70)
        stage2_start = time.time()
        
        converter_dir = "./272-dim-Motion-Representation"
        bvh_full_path = os.path.join(mmm_dir, bvh_path)
        print(f"  Input: {npy_full_path}")
        print(f"  Output: {bvh_full_path}")
        
        convert_cmd = [
            "bash", "-c",
            f"cd {os.path.join(mmm_dir, converter_dir)} && "
            f"python representation_272_to_bvh.py "
            f"--model_path ./body_models/human_model_files "
            f"--gender NEUTRAL "
            f"--poses {npy_full_path} "
            f"--output {bvh_full_path} "
            f"--fps {req.fps}"
        ]
        
        print(f"  Command: representation_272_to_bvh.py")
        print(f"  Timeout: 60 seconds")
        print("  ⏳ Converting to BVH format...")
        print("  " + "─" * 68)
        
        result = subprocess.run(convert_cmd, capture_output=False, timeout=60)
        
        print("  " + "─" * 68)
        stage2_time = time.time() - stage2_start
        print(f"  ⏱️  Stage 2 took: {stage2_time:.1f} seconds")
        
        if result.returncode != 0:
            print(f"  ❌ Return code: {result.returncode}")
            error_msg = f"BVH conversion failed with return code {result.returncode}"
            raise HTTPException(status_code=500, detail=error_msg)
        
        if not os.path.exists(bvh_full_path):
            print(f"  ❌ BVH file not created!")
            raise HTTPException(status_code=500, detail="BVH file was not created")
        
        bvh_size = os.path.getsize(bvh_full_path) / 1024  # KB
        print(f"  ✓ BVH file created ({bvh_size:.1f} KB)")
        
        # Copy to public directory
        print("\n📦 Preparing files for download...")
        bvh_filename = f"{file_name}_{req.motion_length}.bvh"
        bvh_final = os.path.join(PUBLIC_DIR, bvh_filename)
        shutil.copyfile(bvh_full_path, bvh_final)
        print(f"  ✓ Copied BVH to public: /public/{bvh_filename}")
        
        # Check for HTML visualization
        html_path = bvh_full_path.replace('.bvh', '.html')
        html_url = None
        if os.path.exists(html_path):
            html_filename = f"{file_name}_{req.motion_length}.html"
            html_final = os.path.join(PUBLIC_DIR, html_filename)
            shutil.copyfile(html_path, html_final)
            html_url = f"/public/{html_filename}"
            html_size = os.path.getsize(html_final) / 1024  # KB
            print(f"  ✓ Copied HTML to public: {html_url} ({html_size:.1f} KB)")
        else:
            print(f"  ℹ️  No HTML visualization generated")
        
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print(f"✅ SUCCESS! Total time: {total_time:.1f} seconds")
        print(f"   - Stage 1 (generation): {stage1_time:.1f}s")
        print(f"   - Stage 2 (BVH conversion): {stage2_time:.1f}s")
        print(f"   - Files ready at: /public/{bvh_filename}")
        print("=" * 70 + "\n")
        
        response = {
            "success": True,
            "bvh_filename": bvh_filename,
            "bvh_url": f"/public/{bvh_filename}",
            "html_url": html_url,
            "message": f"Generated {req.motion_length}-frame motion from '{req.text_prompt}'",
            "timing": {
                "total_seconds": round(total_time, 2),
                "generation_seconds": round(stage1_time, 2),
                "conversion_seconds": round(stage2_time, 2)
            },
            "model_info": {
                "model": "MMM 272-dim",
                "vq_model": "2025-10-29-18-50-51_vq_272",
                "trans_model": "2025-10-30-19-32-35_trans_name",
                "fid": 0.093
            },
            "request": {
                "text_prompt": req.text_prompt,
                "motion_length": req.motion_length,
                "fps": req.fps
            }
        }
        
        return response
        
    except subprocess.TimeoutExpired:
        print("\n" + "=" * 70)
        print("❌ TIMEOUT ERROR")
        print("   Generation took longer than 5 minutes")
        print("=" * 70 + "\n")
        raise HTTPException(status_code=504, detail="Generation timed out (>5 minutes)")
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print("\n" + "=" * 70)
        print("❌ UNEXPECTED ERROR")
        print(f"   Type: {type(e).__name__}")
        print(f"   Message: {str(e)}")
        print("─" * 70)
        print("Full traceback:")
        print(error_trace)
        print("=" * 70 + "\n")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    """API info"""
    return {
        "name": "MMM 272-Dim Motion Generation API",
        "version": "1.0.0",
        "endpoints": {
            "/generate": "POST - Generate motion from text prompt",
            "/public/{filename}": "GET - Download generated BVH/HTML files"
        },
        "example": {
            "endpoint": "/generate",
            "method": "POST",
            "body": {
                "text_prompt": "a person walks forward",
                "motion_length": 156,
                "fps": 30
            }
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("  MMM 272-Dim Text-to-Motion Generation API")
    print("=" * 60)
    print()
    print("Starting server on http://0.0.0.0:8001")
    print()
    print("Endpoints:")
    print("  POST /generate - Generate motion from text")
    print("  GET  /public/{filename} - Download generated files")
    print()
    print("=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8001)


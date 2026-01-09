# MMM 272-Dim Text-to-Motion API

FastAPI server for generating human motion from text descriptions using the MMM 272-dimensional motion representation model.

## Features

- 🎬 **Text-to-Motion Generation**: Generate realistic human motion from natural language descriptions
- 🎯 **High Quality**: FID score of 0.093 on HumanML3D test set
- 📦 **BVH Export**: Automatic conversion to industry-standard BVH format
- 🚀 **Fast Inference**: Models loaded once at startup for quick generation (~3-5s per request)
- 🌐 **REST API**: Easy integration with any frontend or application

## Quick Start

### 1. Start the API Server

```bash
cd /home/ialzouby/MMM

# Option 1: Local only
./start_api.sh

# Option 2: With ngrok tunnel (for remote access)
python start_with_ngrok.py

# Option 3: Bash script with ngrok
./start_api_ngrok.sh

# Option 4: Manual uvicorn (for production)
uvicorn api_server:app --host 0.0.0.0 --port 8001
```

**Local Access**: `http://localhost:8001`  
**Remote Access**: Use ngrok to get a public URL

### 2. Test the API

```bash
# Run test script
python test_api.py

# Or test with curl
curl -X POST http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{"text_prompt": "a person walks forward", "motion_length": 156}'
```

## API Endpoints

### POST `/generate`

Generate motion from text prompt.

**Request Body:**
```json
{
  "text_prompt": "a person walks forward",
  "motion_length": 156,
  "fps": 30
}
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `text_prompt` | string | "a person walks forward" | Natural language motion description |
| `motion_length` | integer | 156 | Number of frames (e.g., 156 frames ≈ 5.2s at 30fps) |
| `fps` | integer | 30 | Output BVH frame rate |

**Response:**
```json
{
  "success": true,
  "bvh_filename": "a_person_walks_forward.bvh",
  "bvh_url": "/public/a_person_walks_forward.bvh",
  "html_url": "/public/a_person_walks_forward.html",
  "message": "Generated 156-frame motion",
  "model_info": {
    "model": "MMM 272-dim",
    "vq_model": "2025-10-29-18-50-51_vq_272",
    "trans_model": "2025-10-30-19-32-35_trans_name",
    "fid": 0.093
  },
  "request": {
    "text_prompt": "a person walks forward",
    "motion_length": 156,
    "fps": 30
  }
}
```

### GET `/public/{filename}`

Download generated BVH or HTML files.

**Example:**
```bash
curl http://localhost:8001/public/a_person_walks_forward.bvh -O
```

### GET `/`

Get API information and usage examples.

## Model Architecture

### VQVAE
- **Codebook**: 512 entries, 512-dimensional codes
- **Encoder/Decoder**: 3 layers with dilation growth rate of 3
- **Temporal Downsampling**: 4× (stride 4)

### Text-to-Motion Transformer
- **Architecture**: 2 transformer layers + 2 local layers
- **Attention Heads**: 8
- **Embedding Dimension**: 512
- **Text Encoder**: CLIP ViT-B/32

### Motion Representation (272 dimensions)
- **Root velocities** (2D): Local XZ velocities
- **Heading** (6D): Angular velocities in 6D rotation
- **Joint positions** (66D): Local positions for 22 joints (3D each)
- **Joint velocities** (66D): Local velocities for 22 joints (3D each)
- **Joint rotations** (132D): Local rotations for 22 joints (6D each)

## Training Details

- **Dataset**: HumanML3D (272-dim processed version)
- **Training Time**: ~55 hours for 300K iterations
- **Performance**: FID = 0.093, Diversity = 2.01
- **Hardware**: NVIDIA GPU with CUDA support

## Example Prompts

Here are some example text prompts that work well:

```python
# Walking variations
"a person walks forward"
"a person walks backward slowly"
"a person walks in a circle"

# Actions
"a person jumps up and down"
"a person does a backflip"
"a person crouches and walks"
"a person waves hello"
"a person kicks a ball"

# Complex movements
"a person dances energetically"
"a person sits down and stands up"
"a person runs and then stops"
```

## ngrok Setup (Remote Access)

To access the API from anywhere (e.g., for frontend development on another machine):

### Install ngrok

```bash
# Option 1: Snap (Ubuntu/Debian)
snap install ngrok

# Option 2: Download from ngrok.com
curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null
echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | sudo tee /etc/apt/sources.list.d/ngrok.list
sudo apt update && sudo apt install ngrok

# Option 3: Download directly
wget https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz
tar xvzf ngrok-v3-stable-linux-amd64.tgz
sudo mv ngrok /usr/local/bin/
```

### Authenticate ngrok (one-time)

1. Sign up at https://ngrok.com/
2. Get your auth token from https://dashboard.ngrok.com/get-started/your-authtoken
3. Run: `ngrok config add-authtoken YOUR_AUTH_TOKEN`

### Start with ngrok

```bash
cd /home/ialzouby/MMM

# Python script (recommended - shows URL automatically)
python start_with_ngrok.py

# Or bash script
./start_api_ngrok.sh
```

You'll see output like:
```
✅ ngrok tunnel established!
🌍 Public URL: https://abc123.ngrok.io

📡 API Endpoints:
   POST https://abc123.ngrok.io/generate
   GET  https://abc123.ngrok.io/public/{filename}
```

### Use the Public URL

Now you can access the API from anywhere:

```bash
curl -X POST https://abc123.ngrok.io/generate \
  -H "Content-Type: application/json" \
  -d '{"text_prompt": "a person walks", "motion_length": 156}'
```

### ngrok Dashboard

Monitor requests at: http://localhost:4040

## Integration Examples

### Python (requests)

```python
import requests

response = requests.post(
    "http://localhost:8001/generate",
    json={
        "text_prompt": "a person does a backflip",
        "motion_length": 120,
        "fps": 30
    }
)

data = response.json()
print(f"Download BVH: http://localhost:8001{data['bvh_url']}")
```

### JavaScript (fetch)

```javascript
const response = await fetch('http://localhost:8001/generate', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    text_prompt: 'a person does a backflip',
    motion_length: 120,
    fps: 30
  })
});

const data = await response.json();
console.log(`Download BVH: http://localhost:8001${data.bvh_url}`);
```

### cURL

```bash
curl -X POST http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_prompt": "a person does a backflip",
    "motion_length": 120,
    "fps": 30
  }' \
  | jq -r '.bvh_url' \
  | xargs -I {} curl "http://localhost:8001{}" -O
```

## File Structure

```
MMM/
├── api_server.py           # FastAPI server
├── test_api.py             # Test script
├── API_README.md           # This file
├── models/                 # Model definitions
│   ├── vqvae.py
│   └── t2m_trans.py
├── output/
│   ├── vq/                 # VQ model checkpoints
│   ├── t2m/                # Transformer checkpoints
│   ├── api_gen/            # Temporary generation files
│   └── api_public/         # Public served files (BVH, HTML)
└── 272-dim-Motion-Representation/
    └── representation_272_to_bvh.py  # BVH converter
```

## Troubleshooting

### Models Not Found
```
FileNotFoundError: VQ model not found: ./output/vq/...
```
**Solution**: Update model paths in `api_server.py` (lines 51-52) to match your trained model locations.

### BVH Conversion Failed
```
BVH conversion failed: ...
```
**Solution**: Ensure:
1. SMPL models are at `./272-dim-Motion-Representation/body_models/human_model_files/`
2. `chumpy` is installed: `conda activate MMM && pip install git+https://github.com/mattloper/chumpy.git`
3. `smplx` is installed: `pip install smplx`

### CUDA Out of Memory
```
RuntimeError: CUDA out of memory
```
**Solution**: 
- Reduce batch size (currently 1, already minimal)
- Use a smaller motion_length
- Free up GPU memory: `nvidia-smi` to check usage

### Port Already in Use
```
Error: [Errno 98] Address already in use
```
**Solution**: 
```bash
# Find and kill process using port 8001
lsof -ti:8001 | xargs kill -9

# Or use a different port
uvicorn api_server:app --host 0.0.0.0 --port 8002
```

## Performance

| Metric | Value |
|--------|-------|
| **Model Loading** | ~5-10s (one-time at startup) |
| **Generation Time** | ~3-5s per request |
| **BVH Conversion** | ~1-2s |
| **Total (first request)** | ~10-15s |
| **Total (subsequent)** | ~4-7s |
| **Memory Usage** | ~4GB GPU VRAM |

## Citation

If you use this model in your research, please cite:

```bibtex
@inproceedings{mmm2024,
  title={MMM: Generative Masked Motion Model},
  author={Your Name},
  booktitle={Conference},
  year={2024}
}
```

## License

This project is for academic research purposes only.

## Contact

For questions or issues, please contact [your email] or open an issue on GitHub.


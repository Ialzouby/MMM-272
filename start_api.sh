#!/bin/bash
# Start MMM 272-Dim API Server

echo "🚀 Starting MMM 272-Dim Text-to-Motion API"
echo "=========================================="
echo ""

# Activate conda environment
source ~/miniconda3/bin/activate MMM

# Check if models exist
VQ_MODEL="./output/vq/2025-10-29-18-50-51_vq_272/net_last.pth"
TRANS_MODEL="./output/t2m/2025-10-30-19-32-35_trans_name/net_last.pth"

if [ ! -f "$VQ_MODEL" ]; then
    echo "❌ VQ model not found: $VQ_MODEL"
    exit 1
fi

if [ ! -f "$TRANS_MODEL" ]; then
    echo "❌ Transformer model not found: $TRANS_MODEL"
    exit 1
fi

echo "✅ Models found"
echo ""

# Start server
echo "Starting server on http://localhost:8001"
echo "Press Ctrl+C to stop"
echo ""

python api_server.py




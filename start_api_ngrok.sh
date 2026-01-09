#!/bin/bash
# Start MMM API with ngrok tunnel

echo "🚀 Starting MMM 272-Dim API with ngrok"
echo "=========================================="
echo ""

# Activate conda environment
source ~/miniconda3/bin/activate MMM

# Check if ngrok is installed
if ! command -v ngrok &> /dev/null; then
    echo "❌ ngrok not found!"
    echo "   Install: https://ngrok.com/download"
    echo "   Or: snap install ngrok"
    exit 1
fi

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
echo "✅ ngrok installed"
echo ""

# Kill any existing processes on port 8001
echo "🧹 Cleaning up port 8001..."
lsof -ti:8001 | xargs kill -9 2>/dev/null || true

# Start API server in background
echo "🚀 Starting API server on port 8001..."
python api_server.py > api_server.log 2>&1 &
API_PID=$!

# Wait for server to start
echo "⏳ Waiting for server to start..."
sleep 5

# Check if server is running
if ! curl -s http://localhost:8001/ > /dev/null; then
    echo "❌ API server failed to start"
    echo "   Check api_server.log for errors"
    kill $API_PID 2>/dev/null
    exit 1
fi

echo "✅ API server running (PID: $API_PID)"
echo ""

# Start ngrok tunnel
echo "🌐 Starting ngrok tunnel..."
echo ""
ngrok http 8001 --log=stdout

# Cleanup on exit
trap "echo ''; echo '🛑 Stopping...'; kill $API_PID 2>/dev/null; exit" INT TERM




#!/usr/bin/env python3
"""Start MMM API server with ngrok tunnel"""

import os
import sys
import time
import signal
import subprocess
import requests
from threading import Thread

def start_api_server():
    """Start the API server in a subprocess"""
    print("🚀 Starting API server on port 8001...")
    
    # Kill any existing process on port 8001
    try:
        result = subprocess.run(["lsof", "-ti:8001"], capture_output=True, text=True)
        if result.stdout.strip():
            pids = result.stdout.strip().split('\n')
            for pid in pids:
                subprocess.run(["kill", "-9", pid], capture_output=True)
            time.sleep(1)
    except:
        pass
    
    # Start server (make sure we're in MMM directory)
    api_process = subprocess.Popen(
        ["python", "api_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    
    # Wait for server to be ready
    print("⏳ Waiting for server to start...")
    for i in range(30):
        try:
            response = requests.get("http://localhost:8001/", timeout=1)
            if response.status_code == 200:
                print("✅ API server ready!")
                return api_process
        except:
            time.sleep(1)
    
    print("❌ API server failed to start")
    print("\n" + "=" * 70)
    print("ERROR OUTPUT:")
    print("=" * 70)
    stdout, stderr = api_process.communicate(timeout=2)
    if stdout:
        print("STDOUT:", stdout[-2000:])
    if stderr:
        print("STDERR:", stderr[-2000:])
    print("=" * 70)
    api_process.kill()
    return None

def start_ngrok():
    """Start ngrok tunnel"""
    print("\n🌐 Starting ngrok tunnel...")
    
    ngrok_process = subprocess.Popen(
        ["ngrok", "http", "8001", "--log=stdout"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Wait for ngrok to establish tunnel
    print("⏳ Establishing tunnel...")
    time.sleep(3)
    
    # Get public URL from ngrok API
    try:
        response = requests.get("http://localhost:4040/api/tunnels", timeout=2)
        if response.status_code == 200:
            tunnels = response.json()["tunnels"]
            if tunnels:
                public_url = tunnels[0]["public_url"]
                print("\n" + "=" * 70)
                print("✅ ngrok tunnel established!")
                print("=" * 70)
                print(f"\n🌍 Public URL: {public_url}")
                print(f"\n📡 API Endpoints:")
                print(f"   POST {public_url}/generate")
                print(f"   GET  {public_url}/public/{{filename}}")
                print(f"\n💡 Example:")
                print(f'   curl -X POST {public_url}/generate \\')
                print(f'     -H "Content-Type: application/json" \\')
                print(f'     -d \'{{"text_prompt": "a person walks", "motion_length": 156}}\'')
                print("\n" + "=" * 70)
                print("\nPress Ctrl+C to stop\n")
                return ngrok_process, public_url
    except Exception as e:
        print(f"⚠️  Could not get ngrok URL: {e}")
        print("   Check ngrok dashboard at http://localhost:4040")
    
    return ngrok_process, None

def tail_logs(api_process):
    """Print API server logs in real-time"""
    def print_stdout():
        for line in api_process.stdout:
            print(f"[API] {line}", end='')
    
    def print_stderr():
        for line in api_process.stderr:
            print(f"[API ERROR] {line}", end='', file=sys.stderr)
    
    Thread(target=print_stdout, daemon=True).start()
    Thread(target=print_stderr, daemon=True).start()

def main():
    print("=" * 70)
    print("  MMM 272-Dim Text-to-Motion API with ngrok")
    print("=" * 70)
    print()
    
    # Check if ngrok is installed
    try:
        subprocess.run(["ngrok", "version"], capture_output=True, check=True)
    except:
        print("❌ ngrok not found!")
        print("   Install from: https://ngrok.com/download")
        print("   Or run: snap install ngrok")
        sys.exit(1)
    
    # Start API server
    api_process = start_api_server()
    if not api_process:
        sys.exit(1)
    
    # Start tailing logs
    tail_logs(api_process)
    
    # Start ngrok
    ngrok_process, public_url = start_ngrok()
    
    # Handle Ctrl+C
    def cleanup(signum, frame):
        print("\n\n🛑 Shutting down...")
        if ngrok_process:
            ngrok_process.terminate()
        if api_process:
            api_process.terminate()
        print("✅ Stopped")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    
    # Keep running
    try:
        api_process.wait()
    except KeyboardInterrupt:
        cleanup(None, None)

if __name__ == "__main__":
    main()


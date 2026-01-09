#!/usr/bin/env python3
"""Test script for MMM 272-dim API"""

import requests
import json
import time

BASE_URL = "http://localhost:8001"

def test_generate():
    """Test motion generation"""
    
    print("🚀 Testing MMM 272-dim Generation API")
    print("=" * 60)
    
    # Test cases
    test_cases = [
        {
            "text_prompt": "a person walks forward",
            "motion_length": 156
        },
        {
            "text_prompt": "a person does a backflip",
            "motion_length": 120
        },
        {
            "text_prompt": "a person crouches and walks",
            "motion_length": 180
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}/{len(test_cases)}")
        print(f"   Prompt: '{test['text_prompt']}'")
        print(f"   Length: {test['motion_length']} frames")
        
        print(f"\n⏳ Sending request...")
        start_time = time.time()
        
        try:
            response = requests.post(
                f"{BASE_URL}/generate",
                json=test,
                timeout=120
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                print(f"\n✅ Success! ({elapsed:.1f}s)")
                print(f"   BVH: {BASE_URL}{data['bvh_url']}")
                if data.get('html_url'):
                    print(f"   HTML: {BASE_URL}{data['html_url']}")
                print(f"   Model: {data['model_info']['model']}")
                print(f"   FID: {data['model_info']['fid']}")
            else:
                print(f"\n❌ Error {response.status_code}")
                print(f"   {response.text}")
                
        except requests.exceptions.Timeout:
            print(f"\n⏱️  Request timed out (>120s)")
        except Exception as e:
            print(f"\n❌ Error: {e}")
        
        print("-" * 60)
    
    print(f"\n✨ All tests completed!")


def test_api_info():
    """Test API info endpoint"""
    print("\n📋 Testing API info endpoint...")
    response = requests.get(f"{BASE_URL}/")
    if response.status_code == 200:
        data = response.json()
        print(f"✅ API: {data['name']}")
        print(f"   Version: {data['version']}")
    else:
        print(f"❌ Failed to get API info")


if __name__ == "__main__":
    # Check if server is running
    try:
        requests.get(f"{BASE_URL}/", timeout=2)
        print("✅ Server is running")
    except:
        print("❌ Server is not running!")
        print(f"   Start it with: python api_server.py")
        print(f"   Or: uvicorn api_server:app --host 0.0.0.0 --port 8001")
        exit(1)
    
    test_api_info()
    test_generate()




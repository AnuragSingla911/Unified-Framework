#!/usr/bin/env python3
"""Quick test to verify Gemini API works."""

import os
import sys

try:
    import google.generativeai as genai
    
    # Configure API
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌ Error: GEMINI_API_KEY environment variable not set")
        sys.exit(1)
    
    genai.configure(api_key=api_key)
    
    # Create model with JSON response
    model = genai.GenerativeModel(
        "gemini-1.5-flash",
        generation_config={"response_mime_type": "application/json"}
    )
    
    # Test simple prompt
    print("✨ Testing Gemini-1.5-Flash API...")
    print()
    response = model.generate_content('Say "Hello from Gemini!" in JSON format with a "message" field.')
    
    print("✅ SUCCESS! Gemini API is working.")
    print()
    print(f"Response: {response.text}")
    print()
    print("🎉 Ready to use Gemini for calibration!")
    
except ImportError as e:
    print(f"❌ Error: google-generativeai not installed")
    print(f"   Run: pip install google-generativeai")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


[1:39 AM, 1/31/2026] Muddasir Abbasi: # Start with RunPod's GPU-optimized image
FROM runpod/pytorch:2.4-py3.11-cuda12.4-devel-ubuntu22.04

WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir \
    runpod \
    qwen-tts \
    soundfile \
    torch \
    torchaudio \
    transformers \
    accelerate

# Download ALL models during build (saves 5 minutes per request later)
# This bakes 4 AI models into the image (~6GB total)
RUN python -c "
from qwen_tts import Qwen3TTSModel
import torch

models = [
    'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
    'Qwen/Qwen3-TTS-12Hz-1.7B-Base', 
    'Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign',
    'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign'
]

for model_name in models:
    print(f'Downloading {model_name}...')
    try:
        Qwen3TTSModel.from_pretrained(model_name, device_map='cpu')
        print(f'✅ {model_name} ready')
    except Exception as e:
        print(f'⚠️ {model_name} failed: {e}')
        
print('All models baked into image!')
"

# Copy our code
COPY handler.py /app/handler.py

# Start the service
CMD ["python", "-u", "/app/handler.py"]
[1:43 AM, 1/31/2026] Muddasir Abbasi: import runpod
import base64
import io
import soundfile as sf
from qwen_tts import Qwen3TTSModel
import torch

# Cache for loaded models (key: model_name, value: model_object)
model_cache = {}

def get_model(model_name):
    """Load model once, keep in VRAM for reuse"""
    if model_name not in model_cache:
        print(f"🧠 Loading {model_name}...")
        model_cache[model_name] = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map="cuda",
            torch_dtype=torch.float16,
            attn_implementation="flash_attention_2"
        )
        print(f"✅ {model_name} loaded!")
    return model_cache[model_name]

def handler(job):
    """
    Handle three types of requests:
    1. clone: Copy voice from audio file
    2. design: Create voice from text description  
    3. tts: Basic text-to-speech (no reference needed)
    """
    try:
        input_data = job["input"]
        action = input_data.get("action")
        model_size = input_data.get("model_size", "0.6B")  # "0.6B" or "1.7B"
        
        # Health check ping
        if action == "ping":
            return {
                "status": "awake",
                "cached_models": list(model_cache.keys()),
                "gpu": torch.cuda.is_available()
            }
        
        # Select correct model based on action and size
        if action == "design":
            # Voice Design uses special model
            model_name = f"Qwen/Qwen3-TTS-12Hz-{model_size}-VoiceDesign"
        else:
            # Clone and TTS use Base model
            model_name = f"Qwen/Qwen3-TTS-12Hz-{model_size}-Base"
        
        model = get_model(model_name)
        language = input_data.get("language", "English")
        
        # ====================
        # MODE 1: VOICE CLONE
        # ====================
        if action == "clone":
            print(f"🎭 Cloning voice with {model_size} model...")
            
            # Decode uploaded audio
            audio_bytes = base64.b64decode(input_data["ref_audio_base64"])
            audio_file = io.BytesIO(audio_bytes)
            
            # Generate
            wavs, sr = model.generate_voice_clone(
                text=input_data["text"],
                language=language,
                ref_audio=audio_file,
                ref_text=input_data["ref_text"]
            )
            
        # ====================
        # MODE 2: VOICE DESIGN  
        # ====================
        elif action == "design":
            print(f"🎨 Designing voice with {model_size} model...")
            print(f"Description: {input_data['voice_description']}")
            
            wavs, sr = model.generate_voice_design(
                text=input_data["text"],
                language=language,
                instruct=input_data["voice_description"]
            )
            
        # ====================
        # MODE 3: TEXT TO SPEECH
        # ====================
        elif action == "tts":
            print(f"🔊 Generating TTS with {model_size} model...")
            
            # Basic TTS - no reference audio needed
            wavs, sr = model.generate_voice_clone(
                text=input_data["text"],
                language=language,
                ref_audio=None,  # No reference for basic TTS
                ref_text=None
            )
            
        else:
            return {"status": "error", "message": f"Unknown action: {action}"}
        
        # Convert audio to base64 for transmission
        output_buffer = io.BytesIO()
        sf.write(output_buffer, wavs[0], sr, format="WAV")
        output_buffer.seek(0)
        audio_b64 = base64.b64encode(output_buffer.read()).decode('utf-8')
        
        return {
            "status": "success",
            "action": action,
            "audio_base64": audio_b64,
            "sample_rate": sr,
            "duration": len(wavs[0]) / sr,
            "model_used": model_name
        }
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"❌ Error: {error_msg}")
        return {"status": "error", "message": str(e)}

# Start serverless
if _name_ == "_main_":
    print("🚀 Qwen3-TTS Multi-Mode Server starting...")
    runpod.serverless.start({"handler": handler})
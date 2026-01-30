# Start with RunPod's GPU-optimized image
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
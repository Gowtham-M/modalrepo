import modal
import io
import time
import os
from pathlib import Path

# --- Configuration ---
# Flux.1 [schnell] is open-weights and extremely high quality
HF_MODEL_ID = "enhanceaiteam/Flux-Uncensored-V2"

app = modal.App("flux-unfiltered-gen")

# Flux weights are ~24GB, so we definitely want a persistent volume
volume = modal.Volume.from_name("flux-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "diffusers",
        "transformers",
        "torch",
        "accelerate",
        "fastapi",
        "sentencepiece" # Required for Flux text encoder
    )
)

@app.cls(
    image=image,
    gpu="A100-80GB", # Upgraded from T4 to L4 (24GB VRAM)
    volumes={"/cache": volume},
    container_idle_timeout=60,
    secrets=[modal.Secret.from_name("huggingface")] 
)
class UnfilteredFlux:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import FluxPipeline
        hf_token = os.environ["HF_TOKEN"]
        
        print(f"🚀 Loading {HF_MODEL_ID}...")
        # Flux uses bfloat16 for better precision/stability
        self.pipe = FluxPipeline.from_pretrained(
            HF_MODEL_ID,
            torch_dtype=torch.bfloat16, 
            cache_dir="/cache"
        ).to("cuda")

    @modal.method()
    def generate(self, prompt: str):
        # Flux [schnell] settings: 4 steps, 0.0 guidance
        # It natively supports 768px and 1024px very well
        image = self.pipe(
            prompt,
            num_inference_steps=4, 
            guidance_scale=0.0,
            width=768,
            height=768,
            max_sequence_length=256
        ).images[0]
        
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    @modal.fastapi_endpoint(method="POST")
    def web_gen(self, data: dict):
        from fastapi import Response
        prompt = data.get("prompt", "A high quality portrait")
        image_bytes = self.generate.local(prompt) 
        return Response(content=image_bytes, media_type="image/png")

@app.local_entrypoint()
def main(prompt: str = "A hyper-realistic cyberpunk street at night, 8k resolution"):
    model = UnfilteredFlux()
    
    print(f"🎨 Generating Flux image on Nvidia L4...")
    image_bytes = model.generate.remote(prompt)
    
    output_dir = Path(r"D:\imagessd")
    output_dir.mkdir(parents=True, exist_ok=True) 
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    file_path = output_dir / f"flux_{timestamp}.png"
    
    file_path.write_bytes(image_bytes)
    print(f"✨ Flux image successfully saved to: {file_path}")

import modal

# Optimized image with vllm installed
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git") # Useful for some model downloads
    .pip_install(
        "vllm==0.7.2",       # Moving to a more stable version
        "torch==2.5.1",      # Matching the vLLM requirement
        "setuptools-scm",    # This specifically fixes the _version error
        "wheel"
    )
)

app = modal.App("qdl-vllm-speed", image=image)

@app.cls(gpu="T4", scaledown_window=30)
class LlamaModel:
    @modal.enter()
    def load_model(self):
        from vllm import LLM
        # vLLM automatically handles 4-bit quantization and GPU optimization
        self.llm = LLM(
            model="unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
            trust_remote_code=True,
            max_model_len=2048
        )

    @modal.fastapi_endpoint(method="POST")
    def generate(self, data: dict):
        from vllm import SamplingParams
        
        prompt = data.get("prompt", "")
        sampling_params = SamplingParams(temperature=0.7, max_tokens=256)
        
        # vLLM is designed for high-speed batching and async generation
        result = self.llm.generate([prompt], sampling_params)
        
        return {"response": result[0].outputs[0].text}
import modal

app = modal.App("qdl-quicktest")

# This tells Modal to use a T4 GPU and install the tools we need
image = modal.Image.debian_slim().pip_install("transformers", "torch")

@app.function(gpu="T4", image=image)
def hello_qdl(name):
    return f"Quantum Data Leap is LIVE for {name}! $30 Credits Active."

@app.local_entrypoint()
def main():
    # This runs the function on the CLOUD GPU, not your laptop
    print(hello_qdl.remote("Engineer"))
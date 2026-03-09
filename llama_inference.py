import modal

# 1. Define the environment
image = (
    modal.Image.debian_slim()
    .pip_install("transformers", "torch", "accelerate", "bitsandbytes")
)

app = modal.App("qdl-inference-service", image=image)

@app.cls(gpu="T4", timeout=600)
class LlamaModel:
    @modal.enter()
    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch

        model_id = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            trust_remote_code=True
        )

    @modal.method()
    def generate(self, prompt: str):
        messages = [{"role": "user", "content": prompt}]
        
        # Apply the chat template
        inputs = self.tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to("cuda")

        # FIX: Add ** before inputs
        # This unpacks the dictionary so the model sees 'input_ids' and 'attention_mask'
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=500, 
            do_sample=True, 
            temperature=0.7,
            pad_token_id=self.tokenizer.eos_token_id # Good practice for Llama 3
        )
        
        # Extract only the newly generated tokens
        generated_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
# 2. Local entry point to test it
@app.local_entrypoint()
def main():
    model = LlamaModel()
    response = model.generate.remote("Analyze this banking rule: If a transaction exceeds ₹50,000, flag for manual review.")
    print(f"\nModel Response:\n{response}")
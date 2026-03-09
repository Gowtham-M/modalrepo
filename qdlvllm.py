import modal

# 1. Added fastapi[standard] to satisfy the new Modal requirement
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.48.2",
        "accelerate==1.3.0",
        "bitsandbytes==0.45.0",
        "fastapi[standard]" # <--- THIS FIXES THE WARNING
    )
)

app = modal.App("qdl-vllm-speed", image=image)

@app.cls(gpu="T4", scaledown_window=300)
class GemmaNormal:
    @modal.enter()
    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch

        model_id = "unsloth/gemma-2-2b-it-bnb-4bit"
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )

    @modal.fastapi_endpoint(method="POST")
    def generate(self, data: dict):
        # Using Gemma's specific formatting
        prompt = data.get("prompt", "")
        messages = [{"role": "user", "content": prompt}]
        
        inputs = self.tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to("cuda")
        
        outputs = self.model.generate(
            inputs,
            max_new_tokens=256,
            temperature=0.1,
            repetition_penalty=1.2,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Only decode the new part of the conversation
        new_tokens = outputs[0][len(inputs[0]):]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        return {"response": response.strip()}
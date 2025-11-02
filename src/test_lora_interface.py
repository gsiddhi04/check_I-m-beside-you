import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -------------------- PATHS --------------------
base_model = "distilgpt2"
lora_model_path = "models/smart-wellness-lora"

# -------------------- LOAD MODEL --------------------
print(f"🔍 Loading LoRA model from: {lora_model_path}")

tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model)
model = PeftModel.from_pretrained(model, lora_model_path)

model.eval()

# -------------------- TEST PROMPT --------------------
prompt = "Suggest a healthy breakfast for a college student."
inputs = tokenizer(prompt, return_tensors="pt")

# -------------------- GENERATE OUTPUT --------------------
with torch.no_grad():
    output_tokens = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        repetition_penalty=1.5,
        eos_token_id=tokenizer.eos_token_id,
    )

# -------------------- DECODE OUTPUT --------------------
output_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
print("\n🧠 Model Output:\n", output_text)

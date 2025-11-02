"""
planner_executor.py
-------------------
AI agent logic for Smart Wellness Planner+.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from src.logger import log_interaction

class SmartWellnessAgent:
    def __init__(self, base_model="mistralai/Mistral-7B-v0.1", adapter_path="src/smart-wellness-lora"):
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        self.model = AutoModelForCausalLM.from_pretrained(base_model)
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.mode = "Normal"

    def set_mode(self, mode):
        if mode.lower() in ["exam", "normal"]:
            self.mode = mode.capitalize()
            print(f"🧩 Mode set to: {self.mode}")
        else:
            print("Invalid mode. Choose 'Normal' or 'Exam'.")

    def analyze(self, text):
        prefix = "You are a wellness assistant. "
        if self.mode == "Exam":
            prefix += "This is exam week. Focus on concentration, alertness, and nutrition for energy.\n"
        else:
            prefix += "Focus on general wellness, healthy balance, and recovery.\n"

        prompt = prefix + f"Analyze: {text}\nGive nutrition + one short insight."
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=80)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        log_interaction(self.mode, text, response)
        return response

if __name__ == "__main__":
    agent = SmartWellnessAgent()
    agent.set_mode("Exam")
    print(agent.analyze("Had maggi and coffee, slept 4 hours."))

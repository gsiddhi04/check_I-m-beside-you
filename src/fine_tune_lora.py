# """
# fine_tune_lora.py
# -----------------
# LoRA fine-tuning script for the Smart Wellness Planner+ project.

# Task:
# Map free-text food descriptions → structured nutritional estimates
# (calories, protein, carbs, fat) + 1-sentence insight.

# Output:
# Saves LoRA adapter weights and tokenizer to /models/smart-wellness-lora
# """

# import json

# with open("data/train.jsonl", "r") as f:
#     data_files = f.readlines()  # each line is a JSON object

# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     Trainer,
#     TrainingArguments,
#     DataCollatorForLanguageModeling,
# )
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# import torch
# import os


# # ----------------------- CONFIG ------------------------
# BASE_MODEL = "mistralai/Mistral-7B-v0.1"   # or "EleutherAI/gpt-neo-1.3B" for low VRAM
# DATA_PATH = "data/train.jsonl"
# OUTPUT_DIR = "models/smart-wellness-lora"
# EPOCHS = 3
# BATCH_SIZE = 2
# LR = 1e-4
# MAX_LEN = 512
# # --------------------------------------------------------


# # -------------------- LOAD DATASET -----------------------
# def load_jsonl_dataset(path):
#     # expects each line: {"input": "...", "output": "..."}
#     with open(path, "r") as f:
#         lines = [json.loads(l) for l in f if l.strip()]
#     data = {"text": [f"Input: {x['input']}\nOutput: {x['output']}" for x in lines]}
#     return data


# print("📦 Loading dataset...")
# raw_data = load_jsonl_dataset(DATA_PATH)
# dataset = load_dataset("json", data_files={"train": DATA_PATH})["train"]

# # ------------------- TOKENIZER --------------------------
# print("🔠 Loading tokenizer...")
# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# def tokenize(example):
#     text = f"Input: {example['input']}\nOutput: {example['output']}"
#     return tokenizer(
#         text,
#         truncation=True,
#         max_length=MAX_LEN,
#         padding="max_length"
#     )

# print("🔍 Tokenizing...")
# tokenized = dataset.map(tokenize, batched=False)

# # ------------------ BASE MODEL --------------------------
# print("🧠 Loading base model...")
# model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL,
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     device_map="auto"
# )
# model.resize_token_embeddings(len(tokenizer))

# # ------------------ PREPARE FOR LORA ---------------------
# print("🔧 Applying LoRA configuration...")
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=16,
#     target_modules=["q_proj", "v_proj"],  # works for most transformer models
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
# )

# model = get_peft_model(model, lora_config)

# # ------------------ TRAINING SETUP -----------------------
# print("⚙️ Setting up Trainer...")
# training_args = TrainingArguments(
#     output_dir=OUTPUT_DIR,
#     overwrite_output_dir=True,
#     num_train_epochs=EPOCHS,
#     per_device_train_batch_size=BATCH_SIZE,
#     gradient_accumulation_steps=2,
#     evaluation_strategy="no",
#     learning_rate=LR,
#     fp16=torch.cuda.is_available(),
#     logging_steps=50,
#     save_strategy="epoch",
#     save_total_limit=2,
# )

# data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized,
#     tokenizer=tokenizer,
#     data_collator=data_collator,
# )

# # ------------------- TRAIN ------------------------------
# print("🚀 Starting LoRA fine-tuning...")
# trainer.train()

# # ------------------- SAVE -------------------------------
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# print(f"💾 Saving model to {OUTPUT_DIR}")
# model.save_pretrained(OUTPUT_DIR)
# tokenizer.save_pretrained(OUTPUT_DIR)

# print("✅ Fine-tuning complete. LoRA model saved.")

"""
fine_tune_lora.py
-----------------
LoRA fine-tuning script for the Smart Wellness Planner+ project.
"""

import json
import torch
import os
# from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model
# from peft import LoraConfig




# ----------------------- CONFIG ------------------------
BASE_MODEL = "distilgpt2"
DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = "models/smart-wellness-lora"
EPOCHS = 5         # ⬆️ increase from 3 → 30
BATCH_SIZE = 2
LR = 2e-4            # ⬆️ slightly higher learning rate
MAX_LEN = 256        # shorter context helps small dataset

# --------------------------------------------------------

# -------------------- LOAD DATASET -----------------------
def load_jsonl_dataset(path):
    import json
    # expects each line: {"input": "...", "output": "..."}
    with open(path, "r") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    data = {"input": [x["input"] for x in lines], "output": [x["output"] for x in lines]}
    return data

print("📦 Loading dataset...")
from datasets import Dataset
raw_data = load_jsonl_dataset(DATA_PATH)
dataset = Dataset.from_dict(raw_data)

#------------------- TOKENIZER --------------------------
print("🔠 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

def tokenize(example):
    text = f"Input: {example['input']}\nOutput: {example['output']}"
    return tokenizer(
        text,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length"
    )

print("🔍 Tokenizing...")
tokenized = dataset.map(tokenize, batched=False)

# ------------------ BASE MODEL --------------------------
print("🧠 Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
model.resize_token_embeddings(len(tokenizer))

# ------------------ PREPARE FOR LORA ---------------------
print("🔧 Applying LoRA configuration...")
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=16,
#     target_modules=["q_proj", "v_proj"],  # works for most transformer models
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
# )

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["c_attn"],  
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# ------------------ TRAINING SETUP -----------------------
print("⚙️ Setting up Trainer...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=1,
    learning_rate=LR,
    fp16=torch.cuda.is_available(),
    logging_steps=10,
    save_strategy="no",
    save_total_limit=2,
    report_to="none"
)


data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
tokenized = tokenized.shuffle(seed=42)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ------------------- TRAIN ------------------------------
print("🚀 Starting LoRA fine-tuning...")
trainer.train()

# ------------------- SAVE -------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"💾 Saving model to {OUTPUT_DIR}")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ Fine-tuning complete. LoRA model saved.")
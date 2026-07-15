# Fine-tune GPT-2 with LoRA on UltraChat

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import load_dataset
from transformers import (
    GPT2TokenizerFast,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

OUTPUT_DIR="./gpt2-lora-ultrachat"
BLOCK_SIZE=256
BATCH_SIZE=1
GRAD_ACC=16
EPOCHS=1
LR=2e-4

print("Loading dataset...")
ds=load_dataset("HuggingFaceH4/ultrachat_200k",split="train_sft")

def fmt(ex):
    txt=""
    for m in ex["messages"]:
        if m["role"]=="user":
            txt+=f"User: {m['content']}\n\n"
        elif m["role"]=="assistant":
            txt+=f"Assistant: {m['content']}\n\n"
    return {"text":txt}

ds=ds.map(fmt)
ds=ds.remove_columns([c for c in ds.column_names if c!="text"])

tok=GPT2TokenizerFast.from_pretrained("gpt2")
tok.pad_token=tok.eos_token

def tok_fn(batch):
    return tok(batch["text"],truncation=False)

tok_ds=ds.map(tok_fn,batched=True,remove_columns=["text"])

def group(examples):
    concat={k:sum(examples[k],[]) for k in examples}
    total=(len(concat["input_ids"])//BLOCK_SIZE)*BLOCK_SIZE
    out={k:[concat[k][i:i+BLOCK_SIZE] for i in range(0,total,BLOCK_SIZE)] for k in concat}
    return out

lm=tok_ds.map(group,batched=True)

model=GPT2LMHeadModel.from_pretrained("gpt2")
model.config.use_cache=False
model.gradient_checkpointing_enable()
model.resize_token_embeddings(len(tok))

config=LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["c_attn","c_proj"],
)

model=get_peft_model(model,config)
model.print_trainable_parameters()

collator=DataCollatorForLanguageModeling(tokenizer=tok,mlm=False)

bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported()

args=TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=LR,
    logging_steps=20,
    save_steps=500,
    save_total_limit=2,
    fp16=not bf16,
    bf16=bf16,
    report_to="none",

)

trainer=Trainer(
    model=model,
    args=args,
    train_dataset=lm,
    data_collator=collator,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tok.save_pretrained(OUTPUT_DIR)
print("Saved to",OUTPUT_DIR)
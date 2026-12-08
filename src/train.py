
import torch
import os
from transformers import AutoModelForCausalLM , AutoTokenizer
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
import matplotlib.pyplot as plt


def train_lora(
    train_dataset,
    val_dataset,
    max_length,
    MODEL_ID="Qwen/Qwen2.5-Coder-1.5B-Instruct"
):
    # TODO 1:
    # Load the base model for training.
    # Select BF16 if supported, otherwise FP16.
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    use_bf16 = torch.cuda.is_bf16_supported()
    use_fp16 = not use_bf16

    model_dtype = (
        torch.bfloat16 if use_bf16
        else torch.float16
    )
    model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=model_dtype
    )
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # TODO 2:
    # Create LoraConfig using:
    # r=8
    # lora_alpha=16
    # lora_dropout=0.05
    # target_modules=["q_proj", "v_proj"]
    # task_type="CAUSAL_LM"
    lora_config=LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj","v_proj"],
        task_type="CAUSAL_LM"
    )
    # TODO 3:
    # Configure SFTConfig:
    # learning_rate=2e-4
    # epochs=2
    # batch_size=2
    # gradient_accumulation_steps=8
    # eval_strategy="epoch"
    # save_strategy="epoch"
    # completion_only_loss=True
    # gradient_checkpointing=True
    sft_config=SFTConfig(
        output_dir="./configs",
        learning_rate=2e-4,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        eval_strategy="epoch",
        save_strategy="epoch",
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant" : False},
        max_length=max_length,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    # TODO 4:
    # Initialize SFTTrainer.
    # Use your prepared train and validation sets.
    # Pass the LoRA configuration.
    trainer=SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    # TODO 5:
    # Print trainable parameter counts.
    trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(trainable_parameters)
    # TODO 6:
    # Execute trainer.train().
    trainer.train()
    # TODO 7:
    # Save the adapter and tokenizer.
    ADAPTER_DIR="./configs"
    trainer.save_model(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    config_path = os.path.join(ADAPTER_DIR, "adapter_config.json")
    return trainer , config_path

def extract_training_logs(log_history):
    train_steps=[]
    train_losses=[]

    eval_steps=[]
    eval_losses=[]

    for entry in log_history :
        if "step" and "loss" in entry :
            train_steps.append(log_history["step"])
            train_losses.append(log_history["loss"])
        if "step" and "eval_loss" in entry :
            eval_steps.append(log_history["step"])
            eval_losses.append(log_history["eval_loss"])
    return{
        "train_steps" : train_steps,
        "train_losses":train_losses,
        "eval_steps" :eval_steps,
        "eval_losses":eval_losses
    }

def plot_training_curves(logs):
    plt.figure(figsize=(8,5))
    plt.plot(logs["train_steps"] , logs["train_losses"] , markers="o" , labels="Training loss")
    plt.plot(logs["eval_steps"] , logs["eval_losses"] , markers="s" , labels="validation loss")
    best_idx=min(range(len(logs["eval_losses"])),key=lambda i :logs["eval_losses"][i])
    best_step=logs["eval_steps"][best_idx]
    best_loss=logs["eval_losses"][best_idx]
    plt.axvline(x=best_loss,  color="#2ca02c",
            linestyle="--",
            alpha=0.8,
            label=f"Lowest Eval Loss ({best_loss:.4f} @ Step {best_step})")
    plt.xlabel("steps")
    plt.ylabel("loss")
    plt.title("training vs validation loss per step")
    plt.legend()
    plt.grid(True)
    plt.show()

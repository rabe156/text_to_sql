
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import PeftModel


def load_finetuned_model(
    adapter_path,
    MODEL_ID="Qwen/Qwen2.5-Coder-1.5B-Instruct"
):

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
        dtype=model_dtype,
        device_map="auto"
        )
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model=PeftModel.from_pretrained(model,adapter_path)
    model.eval()
    return model, tokenizer

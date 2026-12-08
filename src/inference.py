
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import PeftModel
import json
from pathlib import Path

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



def save_experiment(
    run_name,
    config,
    metrics,
    predictions,
    log_history=None,
    output_dir="./outputs/experiments"
):

    out_path=Path(output_dir)/run_name
    out_path.mkdir(parents=True ,exist_ok=True)

    with open(out_path/"config.json" , "w" ,encoding="utf-8") as f :
        json.dump(config,f,indent=2,ensure_ascii=False)

    with open(out_path/"metrics.json" , "w" ,encoding="utf-8") as f :
        json.dump(metrics,f,indent=2,ensure_ascii=False)   
    
    with open(out_path/"predictions.json" , "w" ,encoding="utf-8") as f :
        json.dump(predictions,f,indent=2,ensure_ascii=False)

    if log_history is not None :
        with open(out_path/"log_history.json" , "w" ,encoding="utf-8") as f :
            json.dump(log_history,f,indent=2,ensure_ascii=False)
    return out_path

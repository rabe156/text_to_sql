# Text-to-SQL Fine-Tuning with LoRA

A modular, end-to-end experiment that fine-tunes **Qwen2.5-Coder-1.5B-Instruct** to translate natural-language questions and database schemas into SQL using Low-Rank Adaptation (LoRA). The project compares the original instruction-tuned model with the adapted model on validation and held-out test examples.

**Key result:** on 150 held-out test examples, strict exact-match accuracy increased from **11.33% to 24.67%** (+13.33 percentage points), while SQLGlot parsing validity increased from **65.33% to 100%**. Only 1,089,536 parameters were trained (approximately 0.071% of the base model).

## Results

The following results were recorded during the Kaggle experiment. Each evaluation split contains 150 examples.

| Split | Metric | Base model | LoRA model | Change (pp) |
|---|---|---:|---:|---:|
| Validation | Exact-match accuracy | 18.67% (28/150) | 22.67% (34/150) | +4.00 |
| Validation | SQL parsing validity | 64.67% (97/150) | 100.00% (150/150) | +35.33 |
| Test | Exact-match accuracy | 11.33% (17/150) | 24.67% (37/150) | +13.33 |
| Test | SQL parsing validity | 65.33% (98/150) | 100.00% (150/150) | +34.67 |

The held-out exact-match score improved by approximately 117.65% relative to the baseline, or 20 additional exact matches on net. The adapter eliminated SQL parsing failures in these two evaluated samples. Parsing success, however, does not guarantee that the queries answer the questions correctly.

### Training behavior

- Training ran for two epochs on two NVIDIA Tesla T4 GPUs (16 GB VRAM each), using FP16.
- The run completed 64 optimizer steps, consistent with an effective batch size of 32 examples across the two GPUs.
- The best validation loss was approximately **0.30135** at step 64.
- Training and validation loss decreased overall. With only two validation measurements, this is not enough to rule out overfitting in a longer run.

## Project structure

```text
text_to_sql_lora/
├── notebooks/
│   └── main.ipynb           # End-to-end experiment orchestration
├── src/
│   ├── prepare_dataset.py  # Cleaning, deduplication, splits, chat formatting
│   ├── evaluate.py         # Generation, SQL metrics, paired comparison
│   ├── train.py            # LoRA training and loss-curve visualization
│   └── inference.py        # Adapter loading and experiment serialization
├── configs/                # Generated adapter, tokenizer and checkpoints
├── outputs/                # Generated experiment reports
├── requirements.txt
└── README.md
```

## Dataset and preprocessing

The experiment uses [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql). The relevant fields are `sql_prompt`, `sql_context` and `sql`.

1. Remove examples with missing or empty required fields.
2. Deduplicate by normalized question and database schema, retaining the first occurrence.
3. Exclude test-pool examples whose normalized keys appear in the original cleaned training pool.
4. Create reproducible subsets with seed 42: 1,000 training, 150 validation and 150 test examples.
5. Assert that normalized question-schema keys do not overlap between the selected splits.
6. Convert examples into conversational prompt-completion records and measure full-sequence token lengths.

The system instruction is `You are an expert SQL assistant. Output only valid SQL.` The user message contains the database schema and question; the assistant completion contains the reference SQL. Only completion tokens contribute to the supervised fine-tuning objective.

## Training configuration

| Setting | Value |
|---|---|
| Base model | [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) |
| Method | Supervised fine-tuning (SFT) with PEFT LoRA; no weight quantization |
| Hardware (recorded run) | 2 × NVIDIA Tesla T4 |
| Training precision | FP16; BF16 selected automatically on supported GPUs |
| LoRA rank / alpha | 8 / 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Learning rate | `2e-4` |
| Epochs | 2 |
| Per-device train batch size | 2 |
| Gradient accumulation | 8 |
| Effective batch size (recorded run) | 32, except incomplete batches |
| Gradient checkpointing | Enabled, non-reentrant |
| Maximum sequence length | Selected from training token lengths (512, 1024 or 2048) |
| Evaluation / checkpoint saving | Each epoch |
| Best checkpoint selection | Lowest validation loss |
| Generation | Greedy decoding, `do_sample=False`, up to 256 new tokens |
| Trainable parameters | 1,089,536 |

The exact selected maximum sequence length and installed package versions for the recorded run should be recovered from the saved training configuration and Kaggle environment rather than inferred.

## Getting started

### Requirements

- Python environment with CUDA-enabled PyTorch and access to an NVIDIA GPU.
- Internet access (or locally cached copies of the model and dataset).
- Enough storage for the base model, dataset, adapter and training checkpoints.

From the project root:

```bash
python -m pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch build appropriate to your platform using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) if needed. On Kaggle, use the preinstalled CUDA-enabled PyTorch rather than replacing it unnecessarily.

The dependency file contains a proposed Hugging Face stack based on the project setup, not a verified freeze of the successful Kaggle session. To capture exact versions from the original session, see **Reproducibility** below.

### Required runtime fix for the original archive

The successful Kaggle run included a fix to `src/evaluate.py`: malformed generated SQL may raise `TokenError` as well as `ParseError`. Ensure the committed file includes both changes before running:

```python
from sqlglot.errors import ParseError, TokenError

# Inside valid_sql(), around sqlglot.parse(...):
except (ParseError, TokenError):
    return False
```

This is necessary so an invalid prediction is counted as a parsing failure instead of stopping evaluation. Optionally set `report_to="none"` in `SFTConfig` in `src/train.py` to avoid the Weights & Biases login prompt.

### Run locally

Open `notebooks/main.ipynb` from the project root in Jupyter or VS Code, using the environment with the dependencies installed. Execute the cells in order. The first cell locates `src/` and sets the working directory to the project root.

### Run on Kaggle

1. Upload the extracted project directory as a private Kaggle Dataset and attach it to a new notebook.
2. Import `notebooks/main.ipynb` into the Kaggle notebook editor.
3. Enable Internet access and a GPU accelerator. The reported experiment used two T4 GPUs.
4. Install the project dependencies if they are not already available. Replace the notebook's first path-setup cell with the following, substituting the actual uploaded project directory:

```python
import os
import sys
import shutil
from pathlib import Path

SOURCE_ROOT = Path("/kaggle/input/YOUR_DATASET/text_to_sql_lora")
PROJECT_ROOT = Path("/kaggle/working/text_to_sql_lora")

assert (SOURCE_ROOT / "src").is_dir(), "Check the Kaggle input path"
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
shutil.copytree(SOURCE_ROOT / "src", PROJECT_ROOT / "src", dirs_exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
```

Kaggle input files are read-only; training artifacts must be written under `/kaggle/working`. Execute the remaining notebook cells sequentially. Verify the five-example baseline smoke test before launching full evaluation and training. If memory is limited, reduce the per-device train and/or evaluation batch size; adjust accumulation if preserving effective batch size is important.

## Experimental workflow

The notebook prepares the dataset, evaluates the original model, releases GPU memory, trains and saves LoRA adapters, plots loss curves, reloads the adapter, evaluates the same validation examples and saves the comparison. The original notebook ends at validation; the held-out test was run separately after the training configuration was finalized. To reproduce it, append the following cell after the validation comparison:

```python
# Evaluate the saved adapter on the untouched test split.
lora_test_results = evaluate_model(lora_model, lora_tokenizer, sft_test, max_examples=150)
lora_test_metrics = calculate_metrics(lora_test_results)

del lora_model, lora_tokenizer
gc.collect()
torch.cuda.empty_cache()

base_model, base_tokenizer = load_base_model(MODEL_ID)
baseline_test_results = evaluate_model(base_model, base_tokenizer, sft_test, max_examples=150)
baseline_test_metrics = calculate_metrics(baseline_test_results)
test_comparison = compare_models(baseline_test_results, lora_test_results)

print("Baseline test:", baseline_test_metrics)
print("LoRA test:", lora_test_metrics)
print("Exact-match improvement (pp):", test_comparison["exact_match_improvement"])

save_experiment(
    run_name=f"baseline_test_{run_id}",
    config={"model_id": MODEL_ID, "method": "base", "seed": SEED,
            "dataset": "gretelai/synthetic_text_to_sql", "evaluation_split": "test",
            "generation": {"max_new_tokens": 256, "do_sample": False}},
    metrics=baseline_test_metrics,
    predictions=baseline_test_results,
)
save_experiment(
    run_name=f"finetuned_test_{run_id}",
    config={**finetuned_config, "evaluation_split": "test"},
    metrics={**lora_test_metrics,
             "improvement_pp": test_comparison["exact_match_improvement"]},
    predictions=lora_test_results,
    log_history=training_logs,
)
```

## Inference with the trained adapter

Once the adapter has been saved in `configs/`, run the following from the project root in a CUDA-enabled Python environment:

```python
from src.inference import load_finetuned_model
from src.evaluate import generate_sql

model, tokenizer = load_finetuned_model(adapter_path="./configs")
prompt = [
    {"role": "system", "content": "You are an expert SQL assistant. Output only valid SQL."},
    {"role": "user", "content": (
        "### Database Schema:\nCREATE TABLE employees (id INT, name TEXT, age INT);\n\n"
        "### Question:\nFind the names of employees older than 30."
    )},
]
print(generate_sql(model, tokenizer, prompt))
```

The prompt is illustrative; no particular model output is guaranteed. The adapter is not a standalone model and requires the original compatible base model. Pass the adapter directory, not `adapter_config.json`, to the loading function. Do not execute untrusted generated SQL against a production database.

## Evaluation methodology and limitations

- **Exact-match accuracy:** equality of SQL strings after stripping outer whitespace, Markdown fences and trailing semicolons. It is a strict textual metric, not semantic equivalence.
- **SQL parsing validity:** proportion of non-empty predictions accepted by SQLGlot. This does not verify table or column existence, execution correctness, or query safety.
- **Paired comparison:** the same ordered examples and greedy decoding settings are used before and after adaptation. The comparison groups both-correct, baseline-only, LoRA-only and neither-correct examples by exact match. The existing comparison assumes identical ordering; stable example IDs would make alignment more robust.

The dataset is synthetic, and the small held-out set limits statistical conclusions. Normalized exact-key deduplication does not eliminate paraphrased duplicates, conflicting targets or shared schemas. The study does not establish generalization to entirely new databases. SQL execution accuracy and semantic error analysis were not measured. The original base loader uses automatic weight dtype while adapter loading selects GPU precision; matching inference dtype explicitly would strengthen future comparisons. The study does not report latency or peak VRAM measurements.

## Reproducibility and generated artifacts

The notebook uses seed 42 and saves actual adapter and Trainer settings rather than duplicating the hyperparameters manually. Generated files include:

- `configs/adapter_config.json`, adapter weights and tokenizer files, plus training checkpoints.
- `outputs/experiments/baseline_val/`: configuration, metrics and predictions.
- `outputs/experiments/finetuned_val_<timestamp>/`: configuration, metrics, predictions and `log_history.json`.
- Test reports when the appended test cell is run.

For strict dependency reproducibility, capture the actual versions from the successful Kaggle kernel with this cell (run before closing the session):

```python
from importlib.metadata import version
from pathlib import Path

packages = ["torch", "transformers", "datasets", "trl", "peft", "accelerate",
            "sqlglot", "numpy", "matplotlib", "safetensors"]
requirements = "\n".join(f"{name}=={version(name)}" for name in packages) + "\n"
Path("/kaggle/working/requirements-exact.txt").write_text(requirements, encoding="utf-8")
print(requirements)
```

Use those verified versions for the final release. Record Python/CUDA versions, GPU type, model and dataset revisions, and the chosen sequence length with the experiment. A random seed alone does not guarantee identical GPU results.

Before publishing, include the executed notebook and lightweight metrics/logs, and exclude large checkpoints, caches, virtual environments and credentials. If sharing the adapter separately, verify the upstream model and dataset license terms and provide a link to the released adapter. No separate project license is assumed here.

## Technologies

Python · PyTorch · Hugging Face Transformers and Datasets · TRL · PEFT · Accelerate · SQLGlot · NumPy · Matplotlib · Kaggle GPU

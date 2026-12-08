import sqlglot
import re
from sqlglot.errors import ParseError
import torch 
from transformers import AutoTokenizer ,AutoModelForCausalLM
from prepare_dataset import prepare_data

def normalize(sql):
    if not isinstance(sql, str) or not sql.strip():
        return ""

    sql = sql.strip()

    sql = re.sub(
        r"^```(?:sql)?\s*|\s*```$",
        "",
        sql,
        flags=re.IGNORECASE
    )

    return sql.strip().rstrip(";").strip()

def exact_match(prediction, reference):
    normalized_prediction=normalize(prediction)
    normalized_reference=normalize(reference)
    if not normalized_reference or not normalized_prediction :
        return False
    return normalized_prediction == normalized_reference 
    

def valid_sql(prediction):
    # TODO:
    # Try parsing the SQL.
    # Return True or False.
    # Reject empty predictions.
    if not prediction or not isinstance(prediction, str):
        return False

    cleaned = re.sub(r"^```(?:sql)?\s*|\s*```$", "", prediction.strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return False

    try:
        parsed = sqlglot.parse(cleaned)
        # Ensure at least one non-empty SQL statement was parsed
        return len(parsed) > 0 and all(stmt is not None for stmt in parsed)
    except ParseError:
        return False
    
def load_base_model(MODEL_ID="Qwen/Qwen2.5-Coder-1.5B-Instruct"):
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token ==None :
        tokenizer.pad_token=tokenizer.eos_token 
    model=AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype="auto"
    )
    model.eval()
    return model,tokenizer
def generate_sql(model, tokenizer, prompt):
    tokenized_prompt=tokenizer.apply_chat_template(prompt ,add_generation_prompt=True,tokenize=False)
    tokenized_prompt=tokenizer(tokenized_prompt,return_tensors='pt',add_special_token=False).to(model.device)
    model.eval() 
    with torch.no_grad():
        output=model.generate(**tokenized_prompt,max_new_tokens=265 , do_sample=False)
    prompt_length=tokenized_prompt["input_ids"].shape[1]
    generated_sql=tokenizer.decode(output[0][prompt_length:],skip_special_tokens=True).strip()
    return generated_sql


def evaluate_model(
    model,
    tokenizer,
    dataset,
    max_examples=150
):
    results = []

    for example in dataset.select(
        range(min(max_examples, len(dataset)))
    ):
        # TODO 1:
        # Generate SQL using the prompt.
        predicted_sql=generate_sql(model,tokenizer,example["prompt"])
        # TODO 2:
        # Extract reference SQL.
        reference_sql=example["completion"][0]['content']
        # TODO 3:
        # Calculate exact-match and
        # SQL validity.
        match=exact_match(predicted_sql , reference_sql)
        valid=valid_sql(predicted_sql)
        # TODO 4:
        # Store prediction, reference,
        # exact_match and valid_sql.
        results.append({
            "prediction" : predicted_sql,
            "reference" : reference_sql,
            "exact_match" : match , 
            "valid_sql" : valid
        })
    return results
def calculate_metrics(results):
    if not results :
        raise ValueError("no evaluation results")
    total=len(results)

    exact_accuracy=sum(result["exact_match"] for result in results) / total
    sql_validity=sum(result["valid_sql"] for result in results) / total

    return {
        "total_examples": total,
        "exact_match_accuracy": exact_accuracy,
        "sql_validity_rate": sql_validity
    }


def compare_models(
    baseline_results,
    finetuned_results
):

    if len(baseline_results) !=  len(finetuned_results) : 
        raise ValueError("results must have the same lengths")

    baseline_metrics=calculate_metrics(baseline_results)
    finetuned_metrics=calculate_metrics(finetuned_results)

    # TODO 4:
    # Calculate exact-match improvement
    # in percentage points.
    improvement=(finetuned_metrics["exact_match_accuracy"]-baseline_metrics["exact_match_accuracy"])*100
    # TODO 5:
    # Identify examples where:
    # - Both models were correct
    # - Only baseline was correct
    # - Only fine-tuned was correct
    # - Both were incorrect
    both_correct=[]
    only_baseline=[]
    only_finetuned=[]
    both_incorrect=[]
    for (b,f) in (zip(baseline_results,finetuned_results)):
        b_ok=b["exact_match"]
        f_ok=f["exact_match"]
        if b_ok and f_ok :
            both_correct.append([b["reference"] ,b["prediction"] , f["prediction"]])
        if b_ok and not f_ok :
            only_baseline.append([b["reference"] , b["prediction"] , f["prediction"]])
        if not b_ok and f_ok :
            only_finetuned.append([f["reference"] , b["prediction"] , f["prediction"]])
        if not b_ok and not f_ok :
            both_incorrect.append([b["reference"] , b["prediction"] , f["prediction"]])
    comparison={"total" : len(baseline_results),"exact_match_improvement":improvement , "both_correct":both_correct , "only_baseline" : only_baseline , "only_finetuned" : only_finetuned , "both_incorrect" : both_incorrect}
    return comparison

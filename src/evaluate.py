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


def evaluate_baseline(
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
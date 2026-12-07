from datasets import load_dataset
from datasets import Dataset
from transformers import AutoTokenizer
import numpy as np
def prepare_data(DATASET_NAME="gretelai/synthetic_text_to_sql",MODEL_ID="Qwen/Qwen2.5-Coder-1.5B-Instruct"):
    SEED=42
    dataset=load_dataset(DATASET_NAME)
    print(dataset)
    print(dataset["train"].features)

    for i,element in enumerate(dataset['train']) : 
        if i==5 :break
        print(element)
    QUESTION_COL='sql_prompt'
    CONTEXT_COL='sql_context'
    TARGET_SQL_COL='sql'
    example=dataset["train"][0]
    print("questions : ",example[QUESTION_COL])
    print("schema : ",example[CONTEXT_COL])
    print("sql code : ",example[TARGET_SQL_COL])

    def example_key(example):
            return (
                " ".join(example[QUESTION_COL].split()).casefold(),
                " ".join(example[CONTEXT_COL].split())
            )
    def remove_duplicates(ds):
            seen = set()
            keep_indices = []

            for idx, example in enumerate(ds):
                key = example_key(example)

                if key not in seen:
                    seen.add(key)
                    keep_indices.append(idx)

            return ds.select(keep_indices)
    def clean_dataset(dataset):
        required_columns = [
            QUESTION_COL,
            CONTEXT_COL,
            TARGET_SQL_COL
        ]

        initial_count = len(dataset)

        def non_empty(example):
            return all(
                example[col] is not None
                and str(example[col]).strip() != ""
                for col in required_columns
            )

        # Remove missing/empty examples
        dataset = dataset.filter(non_empty)

        missing_count = initial_count - len(dataset)

        # Deduplicate the entire dataset
        before_dedup = len(dataset)

        dataset = remove_duplicates(dataset)

        duplicate_count = before_dedup - len(dataset)

        print("Missing:", missing_count)
        print("Duplicates:", duplicate_count)
        print("Remaining:", len(dataset))

        return dataset

    dataset['train']=clean_dataset(dataset["train"])
    dataset["test"]=clean_dataset(dataset["test"])

    train_keys={example_key(ex) for ex in dataset["train"]}
    dataset["test"]=dataset["test"].filter(lambda ex : example_key(ex) not in train_keys)

    split=dataset["train"].shuffle(seed=SEED).select(range(1150)).train_test_split(test_size=150 ,  seed=SEED )
    train_dataset=split["train"]
    val_dataset=split["test"]
    test_dataset=dataset["test"].shuffle(seed=SEED).select(range(150))

    train_keys={example_key(x) for x in train_dataset}
    val_keys={example_key(x) for x in val_dataset}
    test_keys={example_key(x) for x in test_dataset}

    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)


    def formate(example) :
        user_content=(        
            f"### Database Schema:\n{example[CONTEXT_COL]}\n\n"
            f"### Question:\n{example[QUESTION_COL]}") 
        prompt=[{"role" : "system" , "content" : "You are an expert SQL assistant. Output only valid SQL." },
                {"role" : "user" , "content" : user_content }]
        completion=[{"role" : "assistant" , "content" :example[TARGET_SQL_COL] }]
        return {
                "prompt":prompt,
                "completion":completion
        }
    sft_train=train_dataset.map(formate , remove_columns=train_dataset.column_names)
    sft_val=val_dataset.map(formate , remove_columns=val_dataset.column_names)
    sft_test=test_dataset.map(formate , remove_columns=test_dataset.column_names)

    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID)
    def compute_token_lengths(batch) : 

        total=[]
        for prompt , completion in zip(batch["prompt"] , batch["completion"]):
            full_ids=tokenizer.apply_chat_template(prompt+completion , tokenize=True)
            total.append(len(full_ids))
        return {"total_length" : total}

    sft_train_stats=sft_train.map(compute_token_lengths , batched=True)
    lengths= np.array(sft_train_stats["total_length"])


    print("\n--- Dataset & Token Length Statistics (Train Subset) ---")
    print(f"Total formatted train examples : {len(lengths)}")
    print(f"Min token length               : {lengths.min()}")
    print(f"Mean token length              : {lengths.mean():.1f}")
    print(f"Median (50th pct) token length : {np.median(lengths):.1f}")
    print(f"95th percentile token length   : {np.percentile(lengths, 95):.1f}")
    print(f"Max token length               : {lengths.max()}")
    print(f"Sample token lengths (first 5) : {lengths[:5].tolist()}")
    return {
        "train": sft_train,
        "validation": sft_val,
        "test": sft_test,
        "tokenizer": tokenizer,
        "train_lengths": lengths
    }
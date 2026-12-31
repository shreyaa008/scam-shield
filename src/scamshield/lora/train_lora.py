"""Stage 6: LoRA fine-tune a small LLM to explain scams in short, simple language.

1. Write your examples in data/lora/explanations_seed.csv (columns: message, language, explanation).
   The seed file has 9 examples to show the format. You need 100-200 good ones, checked by a
   native speaker for Hindi and Punjabi.
2. Run (GPU recommended, e.g. Google Colab):
       python -m scamshield.lora.train_lora --epochs 3
3. Try it:  python -m scamshield.lora.generate "Your KYC is expired, share the OTP"
4. Use it in the app: set LLM_BACKEND=lora in .env.

Requires: pip install -r requirements-ml.txt

LoRA in one line: freeze the big model and train two small matrices added to some of its layers.
Only a tiny share of the parameters is trained, so it needs far less memory and time than full
fine-tuning, and the saved adapter is only a few megabytes.
"""
import argparse

import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from .. import config

SYSTEM = (
    "You are Scam Shield. Explain in simple words whether the message is a scam, the warning signs, "
    "and what to do. Never ask for an OTP, PIN or password."
)


def build_example(tokenizer, message: str, language: str, explanation: str, max_len: int) -> dict:
    """Tokenize one example; the loss is computed only on the explanation, not on the prompt."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Language: {language}\nMessage: {message}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = prompt + explanation + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[: len(full_ids)]
    return {"input_ids": full_ids, "labels": labels}


class ExampleDataset(torch.utils.data.Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def make_collate(pad_token_id: int):
    def collate(batch):
        longest = max(len(item["input_ids"]) for item in batch)
        input_ids, labels, attention = [], [], []
        for item in batch:
            pad = longest - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append([1] * len(item["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention),
        }

    return collate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=config.LORA_BASE_MODEL)
    parser.add_argument("--data", default=str(config.LORA_DATA_DIR / "explanations_seed.csv"))
    parser.add_argument("--out", default=str(config.LORA_ADAPTER_DIR))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=512)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model)

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,                   # rank: size of the small matrices; bigger = more capacity
        lora_alpha=2 * args.rank,      # scaling of the LoRA update
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # attention layers of Qwen / Llama style models
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    df = pd.read_csv(args.data)
    examples = [
        build_example(tokenizer, row.message, row.language, row.explanation, args.max_len)
        for row in df.itertuples()
    ]
    print(f"{len(examples)} training examples")

    training_args = TrainingArguments(
        output_dir=str(config.MODELS_DIR / "lora_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=2,
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=config.RANDOM_SEED,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ExampleDataset(examples),
        data_collator=make_collate(tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(args.out)  # saves only the small adapter, not the whole base model
    tokenizer.save_pretrained(args.out)
    print(f"saved LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()

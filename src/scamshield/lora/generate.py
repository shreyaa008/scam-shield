"""Stage 6: generate an explanation with the base model + your trained LoRA adapter.

    python -m scamshield.lora.generate "Your KYC is expired, share the OTP" --language hinglish
"""
import argparse
from pathlib import Path

from .. import config
from .train_lora import SYSTEM


class LoraExplainer:
    def __init__(self, base_model: str = config.LORA_BASE_MODEL, adapter_dir=config.LORA_ADAPTER_DIR):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_dir = Path(adapter_dir)
        if not (adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"No LoRA adapter found in {adapter_dir}. Train one first: python -m scamshield.lora.train_lora"
            )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        base = AutoModelForCausalLM.from_pretrained(base_model)
        self.model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()

    def generate(self, message: str, language: str = "en", max_new_tokens: int = 300) -> str:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Language: {language}\nMessage: {message}"},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with self._torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--language", default="en")
    parser.add_argument("--base-model", default=config.LORA_BASE_MODEL)
    parser.add_argument("--adapter", default=str(config.LORA_ADAPTER_DIR))
    args = parser.parse_args()
    print(LoraExplainer(args.base_model, args.adapter).generate(args.message, args.language, max_new_tokens=40))


if __name__ == "__main__":
    main()

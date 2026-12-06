MODEL_IDS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")


class QwenGenerator:
    def __init__(self, model_id: str, device: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device).eval()
        self.inference_mode = torch.inference_mode

    def __call__(self, prompt: str, *, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        with self.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        prompt_length = inputs["input_ids"].shape[-1]
        return self.tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True).strip()

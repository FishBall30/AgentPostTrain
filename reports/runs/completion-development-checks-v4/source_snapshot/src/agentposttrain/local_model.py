"""Local pinned Qwen 7B NF4 inference; lazy GPU imports, no network calls.

This is Transformers/bitsandbytes, not vLLM. Timing measures synchronous batch
generation, not server throughput or streaming time-to-first-token.
"""
from pathlib import Path
import time

from .model_assets import verify_model, sha256


class LocalQuantizedModel:
    def __init__(self, model_dir, manifest_path, *, adapter_path=None, seed=20261211,
                 max_context=4096, verify=True):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("bounded integer seed required")
        if type(max_context) is not int or not 256 <= max_context <= 8192:
            raise ValueError("max_context must be in [256,8192]")
        if verify is not True:
            raise ValueError("asset verification cannot be disabled")
        self.assets = verify_model(model_dir, manifest_path)
        if (self.assets["model_id"] != "Qwen/Qwen2.5-7B-Instruct"
                or self.assets["revision"] != "a09a35458c702b33eeacc393d103063234e8bc28"):
            raise ValueError("expected fixed official Qwen2.5-7B-Instruct")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support required; no silent CPU fallback")
        torch.set_num_threads(4)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        self.tokenizer.padding_side = "left"
        if not self.tokenizer.is_fast or self.tokenizer.pad_token_id is None:
            raise ValueError("fast tokenizer with actual pad token required")
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, quantization_config=quantization, device_map={"": 0},
            attn_implementation="sdpa")
        if not getattr(self.model, "is_loaded_in_4bit", False) or self.model.config.model_type != "qwen2":
            raise ValueError("expected actual NF4 Qwen2 model")
        self.adapter_sha256 = None
        if adapter_path is not None:
            from peft import PeftModel
            adapter_folder = Path(adapter_path).resolve()
            if not (adapter_folder / "adapter_config.json").is_file() or not (adapter_folder / "adapter_model.safetensors").is_file():
                raise ValueError("local safetensors adapter and its configuration required")
            self.adapter_sha256 = {name: sha256(adapter_folder / name)
                                   for name in ("adapter_config.json", "adapter_model.safetensors")}
            self.model = PeftModel.from_pretrained(self.model, str(Path(adapter_path).resolve()),
                                                  is_trainable=False, local_files_only=True)
        self.model.eval()
        self.max_context, self.seed = max_context, seed
        self.adapter_path = str(adapter_path) if adapter_path else None

    def generate(self, conversations, *, temperature=0.0, max_new_tokens=256):
        if type(conversations) is not list or not conversations or len(conversations) > 16:
            raise ValueError("batch must contain 1..16 conversations")
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be finite in [0,2]")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise ValueError("invalid generation limit")
        rendered = [self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True) for messages in conversations]
        inputs = self.tokenizer(rendered, add_special_tokens=False, padding=True,
                                truncation=False, return_tensors="pt")
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        if max(lengths) + max_new_tokens > self.max_context:
            raise ValueError("CONTEXT_LIMIT; entire batch rejected without truncating JSON")
        inputs = {k: value.to("cuda") for k, value in inputs.items()}
        kwargs = {"do_sample": temperature > 0, "max_new_tokens": max_new_tokens,
                  "use_cache": True, "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            kwargs.update(temperature=float(temperature), top_p=0.95)
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **kwargs)
        self.torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        result = []
        for i, sequence in enumerate(outputs[:, inputs["input_ids"].shape[1]:].tolist()):
            # Strip only generation termination and padding after EOS. Preserve
            # every other special/control token so invalid JSON stays invalid.
            eos = self.tokenizer.eos_token_id
            ended = eos in sequence
            stop = sequence.index(eos) if ended else len(sequence)
            actual = sequence[:stop + int(ended)]
            text = self.tokenizer.decode(sequence[:stop], skip_special_tokens=False)
            result.append({"text": text, "raw_generated_text": self.tokenizer.decode(actual, skip_special_tokens=False),
                           "output_ids": actual, "input_tokens": int(lengths[i]), "output_tokens": len(actual),
                           "finish_reason": "stop" if ended else "length", "batch_seconds": elapsed,
                           "batch_size": len(conversations), "temperature": float(temperature)})
        return result

    def metadata(self):
        return {"assets": self.assets, "backend": "Transformers + bitsandbytes (not vLLM)",
                "quantization": "NF4 double quantization", "compute_dtype": "bfloat16",
                "attention": "sdpa", "device": "cuda:0", "seed": self.seed,
                "adapter_path": self.adapter_path, "max_context": self.max_context,
                "adapter_files_sha256": self.adapter_sha256,
                "torch": self.torch.__version__, "gpu": self.torch.cuda.get_device_name(0),
                "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": self.torch.cuda.max_memory_reserved()}

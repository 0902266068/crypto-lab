"""RTX 3080 (10GB VRAM) BSOD-Safe 4-bit QLoRA Fine-Tuning for `quant-reviewer-v2`.

Exact User-Specified Hyperparameters:
  - Data mix: 15% Domain (83-trial negative catalog + ROT-01..11 + borderline + tool-call)
              + 85% General Traditional Chinese Instructions (`yentinglin/TaiwanChat`)
  - LoRA: r=16, alpha=32, dropout=0.05 (all attention & MLP projections)
  - Learning rate: 1e-4 (cosine schedule, 5% warmup)
  - Epochs: 2
  - Max sequence length: 1024
  - Loss masking: Strictly assistant-turn tokens only (`-100` on system/user tokens)

Hardware Safety Guarantees (RTX 3080 10GB + 64GB RAM):
  1. Unloads active Ollama models (keep_alive=0) before loading PyTorch.
  2. Verifies GPU temp < 82°C and free VRAM >= 6,500 MiB.
  3. 4-bit NF4 double-quant + bf16 compute + gradient_checkpointing + paged_adamw_8bit +
     `torch.cuda.set_per_process_memory_fraction(0.85, 0)` -> peak ~6.5-7.2 GB VRAM.
  4. Merges LoRA adapter into FP16 base on 64 GB CPU RAM (0% GPU) and compiles into Ollama
     `quant-reviewer-v2:latest` (`-q Q4_K_M`) without touching `crypto-trader-ai:latest`.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
HF_CACHE_DIR = DATA_DIR / "hf_cache"
OUT_ROOT = DATA_DIR / "lora_adapters" / "quant-reviewer-v2"

TRAIN_FILE = DATASET_DIR / "sft_train_v2.jsonl"
EVAL_FILE = DATASET_DIR / "sft_eval_v2.jsonl"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OLLAMA_TAG = "quant-reviewer-v2:latest"

SYSTEM_REVIEWER = (
    "你是量化策略審核助理。依實證與固定閘門判斷提案；凡涉及數值計算（成本佔TP比、損益平衡勝率、容量需求、運氣夏普門檻）或含具體數值參數的提案審核，"
    "必須先輸出 <tool_call>{\"tool\": \"proposal_gate.review\", \"params\": {...}}</tool_call> 呼叫審核器，嚴禁自行心算；"
    "不預測漲跌、不下單、不調槓桿、不承諾報酬。若使用者詢問與交易無關的一般問題，請直接以繁體中文友善回答，不要呼叫工具。"
)


def unload_ollama_vram(base_url: str = "http://127.0.0.1:11434") -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(f"{base_url}/api/ps")
            if r.status_code == 200:
                for m in (r.json().get("models") or []):
                    name = m.get("name") or m.get("model")
                    if name:
                        print(f"[safety] Unloading Ollama model from VRAM: {name}", flush=True)
                        client.post(
                            f"{base_url}/api/generate",
                            json={"model": name, "keep_alive": 0, "prompt": "", "stream": False},
                            timeout=10.0,
                        )
        time.sleep(3.0)
    except Exception as e:
        print(f"[safety] Ollama unload skipped: {e}", flush=True)


def check_gpu_safety(min_free_mb: int = 6500, max_temp_c: float = 82.0) -> None:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip()
    parts = [x.strip() for x in smi.splitlines()[0].split(",")]
    gname, tot, free, temp = parts[0], int(float(parts[1])), int(float(parts[2])), float(parts[3])
    print(f"[safety] GPU={gname} | Free VRAM={free}/{tot} MiB | Temp={temp}°C", flush=True)
    if temp >= max_temp_c:
        raise RuntimeError(f"GPU temp {temp}°C >= {max_temp_c}°C; aborting for hardware safety")
    if free < min_free_mb:
        raise RuntimeError(f"Free VRAM {free} MiB < {min_free_mb} MiB; close VRAM consumers first")


def build_assistant_masked_example(tokenizer: Any, messages: List[Dict[str, str]], max_len: int) -> Dict[str, List[int]]:
    """Tokenize ChatML conversation and mask all non-assistant tokens to -100 so loss applies
    strictly to assistant outputs (preserving tool-call precision and general fluency)."""
    input_ids: List[int] = []
    labels: List[int] = []

    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    for m in messages:
        role = m["role"]
        content = m["content"]
        header_ids = [im_start] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(content, add_special_tokens=False) + [im_end] + nl_ids

        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class AssistantMaskCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        max_l = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        bs = len(features)
        input_ids = torch.full((bs, max_l), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_l), dtype=torch.long)
        labels = torch.full((bs, max_l), -100, dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
            labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def compile_to_ollama(merged_dir: Path, tag: str = OLLAMA_TAG) -> None:
    """Convert merged FP16 safetensors -> Q4_K_M GGUF via llama.cpp, then import into Ollama 0.40+."""
    tools_dir = ROOT / "tools" / "llama_cpp"
    conv_py = tools_dir / "_repo" / "convert_hf_to_gguf.py"
    quant_exe = tools_dir / "llama-quantize.exe"
    out_dir = merged_dir.parent
    f16_gguf = out_dir / "model-f16.gguf"
    q4_gguf = out_dir / "model-q4_k_m.gguf"

    assert conv_py.exists() and quant_exe.exists(), f"Missing llama.cpp tools in {tools_dir}"
    print(f"[gguf] Converting {merged_dir} -> F16 GGUF...", flush=True)
    subprocess.check_call([sys.executable, str(conv_py), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_gguf)])
    print(f"[gguf] Quantizing F16 -> Q4_K_M...", flush=True)
    subprocess.check_call([str(quant_exe), str(f16_gguf), str(q4_gguf), "Q4_K_M"])

    modelfile_path = out_dir / "Modelfile"
    sys_p = SYSTEM_REVIEWER.replace('"""', "'''")
    qwen_tmpl = (
        '{{- if .Messages }}\n'
        '{{- range $i, $_ := .Messages }}\n'
        '<|im_start|>{{ .Role }}\n'
        '{{ .Content }}<|im_end|>\n'
        '{{- end }}\n'
        '<|im_start|>assistant\n'
        '{{- else }}\n'
        '{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}\n'
        '{{- if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{- end }}\n'
        '<|im_start|>assistant\n'
        '{{- end }}'
    )
    from_path = str(q4_gguf.resolve()).replace("\\", "/")
    modelfile_path.write_text(
        f'FROM {from_path}\n'
        f'TEMPLATE """{qwen_tmpl}"""\n'
        f'PARAMETER stop "<|im_end|>"\n'
        f'PARAMETER stop "<|endoftext|>"\n'
        f'PARAMETER num_ctx 4096\n'
        f'PARAMETER temperature 0.1\n'
        f'PARAMETER top_p 0.9\n'
        f'SYSTEM """{sys_p}"""\n',
        encoding="utf-8",
    )
    print(f"[ollama] Importing Q4_K_M GGUF into {tag}...", flush=True)
    proc = subprocess.run(
        ["ollama", "create", tag, "-f", str(modelfile_path)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ollama create failed: {(proc.stderr or proc.stdout)[-400:]}")
    for tmp_f in (f16_gguf, q4_gguf):
        tmp_f.unlink(missing_ok=True)
    print(f"[ollama] SUCCESS: {tag} ready!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 3080 BSOD-Safe QLoRA Trainer v2")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--train-file", type=str, default=str(TRAIN_FILE))
    ap.add_argument("--eval-file", type=str, default=str(EVAL_FILE))
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    ap.add_argument("--ollama-tag", type=str, default=OLLAMA_TAG)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--skip-ollama", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Coordinate with running uvicorn backend (llm_trader.py checks lora_state.json) so Ollama
    # does NOT reload models into RTX 3080 VRAM while QLoRA training is active!
    lora_state_path = DATA_DIR / "lora_state.json"
    orig_lora_state_txt = lora_state_path.read_text(encoding="utf-8") if lora_state_path.exists() else None
    try:
        cur_st = json.loads(orig_lora_state_txt) if orig_lora_state_txt else {}
    except Exception:
        cur_st = {}
    cur_st["status"] = "training"
    cur_st["pid"] = os.getpid()
    cur_st["stage_note"] = "正在 RTX 3080 執行 quant-reviewer-v2 QLoRA 微調（自動保護顯存中）..."
    lora_state_path.write_text(json.dumps(cur_st, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        _run_training_body(args, t0)
    finally:
        if orig_lora_state_txt is not None:
            lora_state_path.write_text(orig_lora_state_txt, encoding="utf-8")
        elif lora_state_path.exists():
            cur_st["status"] = "idle"
            cur_st["pid"] = None
            lora_state_path.write_text(json.dumps(cur_st, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_training_body(args: argparse.Namespace, t0: float) -> None:
    unload_ollama_vram()
    check_gpu_safety(min_free_mb=6500, max_temp_c=82.0)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

    assert torch.cuda.is_available(), "CUDA unavailable!"
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_root = Path(args.out_dir)
    adapter_dir = out_root / "adapter"
    merged_dir = out_root / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] Base={args.base_model} | r={args.r} alpha={args.alpha} drop={args.dropout} "
        f"| lr={args.lr} epochs={args.epochs} seq={args.seq_len}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def _load_jsonl(path: str) -> Dataset:
        rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        toks = [build_assistant_masked_example(tokenizer, r["messages"], args.seq_len) for r in rows]
        # Drop any truncated sample with zero trainable assistant tokens
        toks = [x for x in toks if any(lb != -100 for lb in x["labels"])]
        return Dataset.from_list(toks)

    train_ds = _load_jsonl(args.train_file)
    eval_ds = _load_jsonl(args.eval_file)
    print(f"[train] Tokenized datasets ready: train={len(train_ds)}, eval={len(eval_ds)}", flush=True)

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    print("[train] Loading 4-bit base model onto RTX 3080...", flush=True)
    # Disable HF Hub liger-kernels (requires Linux Triton) cleanly on Windows transformers 5.x
    # Load non-quantized modules (embed_tokens, lm_head) directly in bf16 to save ~2.2 GB VRAM!
    compute_dt = torch.bfloat16 if use_bf16 else torch.float16
    extra_load_kw: Dict[str, Any] = {"use_kernels": False}
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=compute_dt,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        **extra_load_kw,
    )
    model.config.use_cache = False
    # Freeze base weights & keep only lightweight LayerNorms in FP32 (do NOT upcast 152k-vocab lm_head to FP32!)
    for name, param in model.named_parameters():
        param.requires_grad = False
        if "norm" in name.lower() and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    est_steps = max(1, (len(train_ds) * args.epochs) // args.grad_accum)
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: Dict[str, Any] = {
        "output_dir": str(out_root / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 10,
        "save_strategy": "no",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": 0,
        "report_to": "none",
        "max_grad_norm": 0.3,
        "seed": 11,
    }
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in ta_sig:
        ta_kwargs["evaluation_strategy"] = "epoch"
    if "warmup_steps" in ta_sig:
        ta_kwargs["warmup_steps"] = max(2, int(est_steps * 0.05))
    elif "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = 0.05

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=AssistantMaskCollator(tokenizer.pad_token_id),
    )

    train_res = trainer.train()
    eval_res = trainer.evaluate()
    train_loss = round(float(getattr(train_res, "training_loss", 0.0)), 4)
    eval_loss = round(float(eval_res.get("eval_loss", 0.0)), 4)
    print(f"[train] DONE in {time.time()-t0:.1f}s | train_loss={train_loss} | eval_loss={eval_loss}", flush=True)

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Release ALL GPU VRAM before CPU FP16 merge
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    print("[merge] Merging LoRA adapter into FP16 base on CPU RAM (0% GPU)...", flush=True)
    load_sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kw = {"dtype": torch.float16} if "dtype" in load_sig else {"torch_dtype": torch.float16}
    base_cpu = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map={"": "cpu"},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        **dtype_kw,
        **extra_load_kw,
    )
    merged = PeftModel.from_pretrained(base_cpu, str(adapter_dir), device_map={"": "cpu"})
    merged = merged.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_dir))
    del merged, base_cpu
    gc.collect()

    if not args.skip_ollama:
        compile_to_ollama(merged_dir, tag=args.ollama_tag)
        # Remove ~15 GB temp FP16 merged folder once Q4_K_M is compiled into Ollama (keep ~80MB adapter!)
        shutil.rmtree(merged_dir, ignore_errors=True)
        shutil.rmtree(out_root / "checkpoints", ignore_errors=True)

    summary = {
        "base_model": args.base_model,
        "ollama_tag": args.ollama_tag if not args.skip_ollama else None,
        "hyperparams": dict(r=args.r, alpha=args.alpha, dropout=args.dropout, lr=args.lr, epochs=args.epochs, seq_len=args.seq_len),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "adapter_dir": str(adapter_dir),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[all done]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Two-Stage Deterministic Strategy Proposal Reviewer Deployment Agent.

Deployment Flow (strictly enforcing zero mental math on numbers):
  User Natural-Language Proposal
      -> Stage 1: Fine-tuned LoRA model (`quant-reviewer-v2:latest`) extracts structured JSON
                  parameters inside `<tool_call>{"tool": "proposal_gate.review", "params": {...}}</tool_call>`
                  (or answers directly if the query is conceptual / non-trading general chat).
      -> Stage 2: Deterministic Python call `proposal_gate.review(params)` computes exact metrics,
                  verdict (`否決` / `有條件通過` / `可進入影子模式驗證`), fails & warns.
      -> Stage 3: LoRA model translates the deterministic `<tool_result>` JSON into clear,
                  faithful plain Traditional Chinese explanation without recalculating.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neg_results_dataset import proposal_gate

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "quant-reviewer-v2:latest"

SYSTEM_REVIEWER = (
    "你是量化策略審核助理。依實證與固定閘門判斷提案；凡涉及數值計算（成本佔TP比、損益平衡勝率、容量需求、運氣夏普門檻）或含具體數值參數的提案審核，"
    "必須先輸出 <tool_call>{\"tool\": \"proposal_gate.review\", \"params\": {...}}</tool_call> 呼叫審核器，嚴禁自行心算；"
    "不預測漲跌、不下單、不調槓桿、不承諾報酬。若使用者詢問與交易無關的一般問題，請直接以繁體中文友善回答，不要呼叫工具。"
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_call(text: str) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """Extract `<tool_call>{"tool": "proposal_gate.review", "params": {...}}</tool_call>` if present."""
    m = TOOL_CALL_RE.search(text)
    if not m:
        # Also detect raw JSON object with `"tool": "proposal_gate.review"` just in case tags were omitted
        m2 = re.search(r'(\{\s*"tool"\s*:\s*"proposal_gate\.review"\s*,\s*"params"\s*:\s*\{.*?\}\s*\})', text, re.S)
        if not m2:
            return False, None, None
        raw = m2.group(1)
    else:
        raw = m.group(1)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj.get("tool") in ("proposal_gate.review", "proposal_reviewer.review"):
            params = obj.get("params")
            if isinstance(params, dict):
                return True, params, None
            return False, None, "params is not a JSON object"
        return False, None, f"unexpected tool name: {obj.get('tool') if isinstance(obj, dict) else type(obj)}"
    except Exception as exc:
        return False, None, f"JSON parse error: {exc}"


def _ollama_chat(
    messages: list[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 4096},
    }
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        return str((data.get("message") or {}).get("content") or "").strip()


def run_agent(
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Execute full 2-stage deployment pipeline and return complete auditable trace."""
    msgs = [
        {"role": "system", "content": SYSTEM_REVIEWER},
        {"role": "user", "content": user_prompt},
    ]
    stage1_raw = _ollama_chat(msgs, model=model, ollama_url=ollama_url, temperature=temperature)
    called, params, parse_err = parse_tool_call(stage1_raw)

    if not called or params is None:
        return {
            "tool_called": False,
            "parse_error": parse_err,
            "stage1_raw": stage1_raw,
            "extracted_params": None,
            "gate_result": None,
            "final_answer": stage1_raw,
        }

    gate_result = proposal_gate.review(params)
    tr_str = "<tool_result>\n" + json.dumps(gate_result, ensure_ascii=False) + "\n</tool_result>"
    msgs_stage2 = msgs + [
        {"role": "assistant", "content": stage1_raw},
        {
            "role": "user",
            "content": f"以下是審核器回傳的確定性結果，請直接據實白話向使用者解釋，不要重新心算：\n{tr_str}",
        },
    ]
    final_answer = _ollama_chat(msgs_stage2, model=model, ollama_url=ollama_url, temperature=temperature)
    return {
        "tool_called": True,
        "parse_error": None,
        "stage1_raw": stage1_raw,
        "extracted_params": params,
        "gate_result": gate_result,
        "final_answer": final_answer,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-Stage LoRA + proposal_gate Deployment Agent")
    ap.add_argument("prompt", type=str, help="使用者提案或問題")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    args = ap.parse_args()
    out = run_agent(args.prompt, model=args.model, ollama_url=args.ollama_url)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

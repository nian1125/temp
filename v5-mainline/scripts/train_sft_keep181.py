#!/usr/bin/env python3
"""SFT warm start on PICK_keep181 for TimeLens2-9B-SFT (qwen3_5).

与 RL 训练输入同分布:
  - student 看干净视频 + GROUNDING_PROMPT(query)
  - 目标答案 = "The event happens in <start> - <end> seconds."
    (与 zwz/train/reward_funcs.extract_time / iou 的解析格式一致)
  - 关闭 thinking (enable_thinking=False, 与 RL 的 chat_template_kwargs 一致)

用法 (8 卡, deepspeed zero2):
  deepspeed --num_gpus 8 scripts/train_sft_keep181.py \
      --model_path /dockerdata/zhenjunchen/models/TimeLens2-9B-SFT \
      --train_file /mnt/250T_ceph/zhenjunchen/data/PICK_keep181/h20_local/v5_train.jsonl \
      --output_dir /dockerdata/zhenjunchen/models/sft-keep181-YYYYMMDD_HHMMSS \
      --num_epochs 3 --per_device_batch_size 1 --gradient_accumulation_steps 2 \
      --learning_rate 1e-5 --deepspeed scripts/zero2_qwen35_nooverlap_full.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qwen_vl_utils import process_vision_info  # noqa: E402

from zwz.data.tvg_opd_dataset import (  # noqa: E402
    GROUNDING_PROMPT,
    _build_video_content,
    _format_response,
    _normalize_spans,
    chat_template_kwargs,
)

def round_half_up(x):
    """四舍五入(4.4→4, 4.5→5)。Python 内置 round 是银行家舍入(4.5→4), 不符合标注口径。"""
    import math
    return int(math.floor(float(x) + 0.5))


ASSISTANT_START = "<|im_start|>assistant"
THINK_END = "</think>\n\n"


# ---------------------------------------------------------------------------
# 与 RL 相同的预处理路径(只把 add_generation_prompt 换成 False 以包含答案)
# ---------------------------------------------------------------------------
def _process_sft_messages(messages, processor):
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
        **chat_template_kwargs(processor),
    )
    text = [text]

    # patch size 随模型 (Qwen3-VL=16 / Qwen2.5-VL=14), 与 _process_video_inputs 一致
    _ps = 16
    for _attr in ("image_processor", "video_processor"):
        _p = getattr(processor, _attr, None)
        _v = getattr(_p, "patch_size", None) if _p is not None else None
        if _v:
            _ps = int(_v)
            break

    images, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=_ps,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    videos_list = video_metadatas = None
    if videos is not None:
        # 与 _process_video_inputs 一致: 帧数裁成偶数(TimeLens processor 的 timestamp interleave 需要)
        def _trim_even(tensor, meta):
            try:
                n = int(tensor.shape[0]) if hasattr(tensor, "shape") else None
                if n is not None and n % 2 == 1:
                    tensor = tensor[:-1]
                    if isinstance(meta, dict) and "frames_indices" in meta:
                        fi = meta["frames_indices"]
                        if len(fi) == n:
                            meta = {**meta, "frames_indices": fi[:-1]}
            except Exception:
                pass
            return tensor, meta

        trimmed = [_trim_even(v[0], v[1]) for v in videos]
        videos_list = [t for t, _ in trimmed]
        video_metadatas = [m for _, m in trimmed]

    inputs = processor(
        text=text,
        images=images,
        videos=videos_list,
        video_metadata=video_metadatas,
        return_tensors="pt",
        do_resize=False,
        **video_kwargs,
    )
    return inputs


def _find_last_subseq(ids, sub):
    n = len(sub)
    if n == 0 or len(ids) < n:
        return -1
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == sub:
            return i
    return -1


class Keep181SFTDataset(Dataset):
    """PICK_keep181 → (input_ids, labels, 视觉张量). 答案段之外 labels=-100."""

    def __init__(self, anno_path, processor, max_video_len=300.0,
                 min_tokens=64, total_tokens=14336, fps=2.0, max_frames=448,
                 round_answer=True):
        self.rows = [json.loads(t) for t in Path(anno_path).read_text().splitlines() if t.strip()]
        if max_video_len and float(max_video_len) > 0:
            kept = [r for r in self.rows if float(r.get("duration", 0)) <= float(max_video_len)]
            if kept:
                self.rows = kept
        self.processor = processor
        self.round_answer = round_answer
        self.data_args = SimpleNamespace(
            min_tokens=min_tokens, total_tokens=total_tokens,
            fps=fps, fps_max_frames=max_frames,
        )
        tok = processor.tokenizer
        self.header_ids = tok.encode(ASSISTANT_START, add_special_tokens=False)
        self.think_end_ids = tok.encode(THINK_END, add_special_tokens=False)
        if not self.header_ids:
            raise RuntimeError("tokenize 失败: assistant 起始标记")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        query = r["query"]
        spans = _normalize_spans(r["span"])
        if self.round_answer:
            # 目标答案用整数(四舍五入), 与模型当前输出风格一致; reward 仍按原始小数 GT 计算
            spans = [[float(round_half_up(s)), float(round_half_up(e))] for s, e in spans]
            spans = [[s, e if e > s else s + 1.0] for s, e in spans]
        answer = _format_response(spans)  # "The event happens in X - Y seconds."

        video_content = _build_video_content(r["video_path"], self.data_args)
        messages = [
            {"role": "user", "content": [
                video_content,
                {"type": "text", "text": GROUNDING_PROMPT.format(query)},
            ]},
            {"role": "assistant", "content": answer},
        ]
        inputs = _process_sft_messages(messages, self.processor)

        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        ids = input_ids.tolist()
        p = _find_last_subseq(ids, self.header_ids)
        if p < 0:
            raise RuntimeError(f"找不到 assistant 起始标记: {r.get('video_path')}")
        # 跳过 <think>\n\n</think>\n\n (RL 里它是 prompt 的一部分, 不算 completion)
        te = _find_last_subseq(ids[p:], self.think_end_ids)
        if te < 0:
            raise RuntimeError(f"找不到 </think> 标记: {r.get('video_path')}")
        start = p + te + len(self.think_end_ids)
        labels[:start] = -100
        labels[attention_mask == 0] = -100

        out = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        for k in ("pixel_values_videos", "pixel_values", "video_grid_thw", "image_grid_thw"):
            if k in inputs:
                out[k] = inputs[k]
        if "second_per_grid_ts" in inputs:
            out["second_per_grid_ts"] = inputs["second_per_grid_ts"]
        if "mm_token_type_ids" in inputs:
            v = inputs["mm_token_type_ids"]
            out["mm_token_type_ids"] = v.squeeze(0) if (v.dim() == 2 and v.size(0) == 1) else v
        return out


class SFTCollator:
    """文本右 padding; 视觉张量沿 dim0 拼接 (Qwen-VL 要求)."""

    def __init__(self, pad_token_id):
        self.pad = 0 if pad_token_id is None else int(pad_token_id)

    def __call__(self, feats):
        max_len = max(f["input_ids"].size(0) for f in feats)
        ids, attn, lbl, mm = [], [], [], []
        has_mm = any("mm_token_type_ids" in f for f in feats)
        for f in feats:
            n = f["input_ids"].size(0)
            pad = max_len - n
            ids.append(F.pad(f["input_ids"], (0, pad), value=self.pad))
            attn.append(F.pad(f["attention_mask"], (0, pad), value=0))
            lbl.append(F.pad(f["labels"], (0, pad), value=-100))
            if has_mm:
                m = f.get("mm_token_type_ids", torch.zeros(n, dtype=torch.long))
                mm.append(F.pad(m, (0, pad), value=0))
        batch = {
            "input_ids": torch.stack(ids),
            "attention_mask": torch.stack(attn),
            "labels": torch.stack(lbl),
        }
        if has_mm:
            batch["mm_token_type_ids"] = torch.stack(mm)

        for key in ("pixel_values_videos", "pixel_values", "video_grid_thw", "image_grid_thw"):
            vals = [f[key] for f in feats if key in f]
            if not vals:
                continue
            if torch.is_tensor(vals[0]):
                batch[key] = torch.cat(vals, dim=0)
            else:
                batch[key] = vals

        spt = [f["second_per_grid_ts"] for f in feats if "second_per_grid_ts" in f]
        if spt:
            # 与 RL collator 一致: 扁平的 Python list(模型自己按 batch 切)
            flat = []
            for v in spt:
                if torch.is_tensor(v):
                    flat.extend(v.reshape(-1).tolist())
                elif isinstance(v, (list, tuple)):
                    flat.extend(v)
                else:
                    flat.append(v)
            batch["second_per_grid_ts"] = flat
        return batch


def _find_visual(model):
    visual = None
    for attr in ("visual", "vision_model", "vision_tower"):
        if hasattr(model, attr):
            visual = getattr(model, attr)
            break
    if visual is None and hasattr(model, "model"):
        for attr in ("visual", "vision_model", "vision_tower"):
            if hasattr(model.model, attr):
                visual = getattr(model.model, attr)
                break
    return visual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--train_file", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--num_epochs", type=float, default=3.0)
    ap.add_argument("--per_device_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=2)
    ap.add_argument("--learning_rate", type=float, default=1e-5)
    ap.add_argument("--lr_scheduler_type", type=str, default="cosine")
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--logging_steps", type=int, default=1)
    ap.add_argument("--save_strategy", type=str, default="epoch")
    ap.add_argument("--save_steps", type=int, default=0,
                    help="save_strategy=steps 时每多少步存一次(0=不传)")
    ap.add_argument("--save_total_limit", type=int, default=5)
    ap.add_argument("--max_video_len", type=float, default=300.0)
    ap.add_argument("--min_tokens", type=int, default=64)
    ap.add_argument("--total_tokens", type=int, default=14336)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_frames", type=int, default=448)
    ap.add_argument("--freeze_vision_tower", type=str, default="True")
    ap.add_argument("--bf16", type=str, default="True")
    ap.add_argument("--gradient_checkpointing", type=str, default="True")
    ap.add_argument("--deepspeed", type=str, default="")
    ap.add_argument("--report_to", type=str, default="none")
    ap.add_argument("--seed", type=int, default=42)
    # deepspeed launcher 会给每个 rank 传 --local_rank=N(必须接住, 否则 argparse 报 unrecognized arguments)
    ap.add_argument("--local_rank", type=int, default=-1)
    ap.add_argument("--dataloader_num_workers", type=int, default=0,
                    help="视频解码并行进程数。0=主进程串行解码(慢); 建议 4~6")
    ap.add_argument("--round_answer", type=str, default="True",
                    help="目标答案取整(四舍五入); 默认 True, 保持模型整数输出风格")
    args = ap.parse_args()

    def _bool(s):
        return str(s).strip().lower() in ("1", "true", "yes", "y", "on")

    is_main = int(__import__("os").environ.get("RANK", "0")) == 0

    def _log(*a):
        if is_main:
            print(*a, flush=True)

    # ---- processor / model ----
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    processor.pad_token = tok.pad_token
    processor.pad_token_id = tok.pad_token_id

    _log(f"[SFT] loading model: {args.model_path}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    visual = _find_visual(model)
    if visual is None:
        raise AttributeError("Cannot find vision tower")
    if _bool(args.freeze_vision_tower):
        for p in visual.parameters():
            p.requires_grad = False
        _log("[SFT] vision tower frozen")
    if hasattr(visual, "merger"):
        for p in visual.merger.parameters():
            p.requires_grad = not _bool(args.freeze_vision_tower)

    if _bool(args.gradient_checkpointing):
        model.enable_input_require_grads()

    # ---- dataset ----
    ds = Keep181SFTDataset(
        args.train_file, processor,
        max_video_len=args.max_video_len,
        min_tokens=args.min_tokens, total_tokens=args.total_tokens,
        fps=args.fps, max_frames=args.max_frames,
        round_answer=_bool(args.round_answer),
    )
    _log(f"[SFT] dataset rows: {len(ds)}")
    if len(ds) == 0:
        raise SystemExit("FATAL: empty dataset")

    collator = SFTCollator(tok.pad_token_id)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        **({"save_steps": args.save_steps} if args.save_steps > 0 else {}),
        save_total_limit=args.save_total_limit,
        bf16=_bool(args.bf16),
        gradient_checkpointing=_bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": True},
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to=args.report_to,
        seed=args.seed,
        deepspeed=(args.deepspeed or None),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    # 兜底: 原模型目录里的 chat_template.jinja 若没被 save_pretrained 写出, 直接拷
    try:
        import shutil
        src_tpl = Path(args.model_path) / "chat_template.jinja"
        dst_tpl = Path(args.output_dir) / "chat_template.jinja"
        if src_tpl.is_file() and not dst_tpl.is_file():
            shutil.copy2(src_tpl, dst_tpl)
    except Exception:
        pass
    _log(f"[SFT] saved model + processor -> {args.output_dir}")


if __name__ == "__main__":
    main()

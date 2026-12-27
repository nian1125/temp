# Copyright (c) 2025 Jun Zhang. Licensed under the BSD-3-Clause License.
# Original code copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import hashlib
import json as _json
import os

try:
    import cv2
except ImportError:
    cv2 = None
import imageio
import nncore
import numpy as np
import torch
from nncore.engine import set_random_seed
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluation.utils import GroundingDataset
from timelens.dataset.timelens_data import DATASET_DICT
from timelens.utils import extract_time


# ---------------------------------------------------------------------------
# Coarse-box video generation (写 mp4 文件, 保留 Qwen3-VL timemaker 时间定位)
# ---------------------------------------------------------------------------

def _add_red_border(frame, border_width=8):
    """画红框"""
    frame = frame.copy()
    draw = ImageDraw.Draw(frame)
    w, h = frame.size
    for i in range(border_width):
        draw.rectangle([i, i, w - 1 - i, h - 1 - i], outline="red")
    return frame


def _read_video_frames(video_path):
    """cv2 读取所有帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames, fps


def _to_even(arr):
    h, w = arr.shape[:2]
    return arr[: h - (h % 2), : w - (w % 2)]


def _write_video(frames, fps, output_path):
    """PIL 帧列表 → mp4"""
    writer = imageio.get_writer(output_path, format="FFMPEG", fps=float(fps),
                                codec="libx264", macro_block_size=1,
                                output_params=["-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    for frame in frames:
        writer.append_data(_to_even(np.asarray(frame)))
    writer.close()


def _make_coarsebox_video(video_path, gt_start, gt_end, cache_dir, zoom_expand=1.5):
    """生成 coarse_box 视频: GT 1.5× 粗窗口内帧加红框, 缓存到 disk.
    
    保留完整帧率和所有帧, Qwen processor 读取后按 FPS 采样 — timemaker 正确工作。
    """
    cache_key = hashlib.md5(
        f"{video_path}_{gt_start:.2f}_{gt_end:.2f}_{zoom_expand}".encode()
    ).hexdigest()[:16]
    os.makedirs(cache_dir, exist_ok=True)
    cached_path = os.path.join(cache_dir, f"cb_{cache_key}.mp4")
    if os.path.exists(cached_path):
        return cached_path

    frames, fps = _read_video_frames(video_path)
    _cc = (gt_start + gt_end) / 2.0
    _ch = (gt_end - gt_start) / 2.0 * zoom_expand

    marked = []
    for i, frame in enumerate(frames):
        ts = i / fps if fps > 0 else 0.0
        in_coarse = (_cc - _ch) <= ts <= (_cc + _ch)
        marked.append(_add_red_border(frame) if in_coarse else frame)

    _write_video(marked, fps, cached_path)
    return cached_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_path", required=True, help="Output prediction path")
    parser.add_argument("--model_path", required=True, help="Path to the model")
    parser.add_argument("--min_tokens", type=int, default=16)
    parser.add_argument("--total_tokens", type=int, default=3584)
    parser.add_argument("--fps", type=int, default=2)

    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--chunk",
        type=int,
        default=1,
        help="Number of chunks to split the dataset for distributed evaluation. Default is 1.",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default is 42.",
    )
    parser.add_argument(
        "--coarse_box",
        action="store_true",
        help="Replace input video with coarse-box version (red border on frames near GT, written to mp4).",
    )
    parser.add_argument(
        "--redblue",
        action="store_true",
        help="Use red+blue border video (red=GT, blue=other queries). Requires pregen_redblue_videos.py cache.",
    )
    parser.add_argument(
        "--coarse_box_cache",
        type=str,
        default="/dockerdata/zhenjunchen/cache/coarse_box_videos",
        help="Cache directory for generated coarse-box videos.",
    )
    parser.add_argument(
        "--redblue_manifest",
        type=str,
        default="",
        help="manifest.json from pregen_redblue_custom.py: maps "
             "'<video_path>|<gt_start>|<gt_end>' -> cached red/blue mp4. "
             "Takes precedence over the hardcoded redblue cache dir.",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Custom prompt file (uses {query} placeholder). Overrides default GROUNDER_PROMPT.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=10,
        help="Number of DataLoader workers. Default 10. Reduce for long videos (ANet) to avoid OOM.",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    args.seed = set_random_seed(args.seed)
    print(f"Setting random seed to {args.seed}")

    pred_path = f"{args.pred_path}_{args.index}.jsonl"

    print(
        f"Dataset: {args.dataset}({args.split}) | Chunk: {args.chunk} | "
        f"Index: {args.index} | Output Path: {pred_path}"
    )

    assert args.device == "auto", (
        'Device should be set to "auto" for multi-GPU evaluation.'
    )

    # Save metadata for traceability
    output_dir = os.path.dirname(pred_path)
    os.makedirs(output_dir, exist_ok=True)
    metadata = {
        "model_path": args.model_path,
        "dataset": args.dataset,
        "split": args.split,
        "chunk": args.chunk,
        "index": args.index,
        "min_tokens": args.min_tokens,
        "total_tokens": args.total_tokens,
        "fps": args.fps,
        "seed": args.seed,
        "decoding": "greedy (do_sample=False, temperature=None, top_p=None, top_k=None)",
        "max_new_tokens": 512,
        "dtype": "float16",
        "attn_implementation": "sdpa",
        "do_resize": False,
        "prompt": "Please find the visual event described by the sentence '{query}', determining its starting and ending times. The format should be: 'The event happens in <start time> - <end time> seconds'.",
        "downsample_rate": 32,
        "coarse_box": args.coarse_box,
        "coarse_box_cache": args.coarse_box_cache,
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        _json.dump(metadata, f, indent=2)
    print(f"[Metadata] saved to {meta_path}")

    # 对齐 V100: 强制 fp16 + sdpa（H20 原生支持 bf16，但为跨平台一致用 fp16）
    _dtype = torch.float16
    _attn = "sdpa"

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=_dtype,
        attn_implementation=_attn,
        device_map=args.device,
    ).eval()

    # Load processor (model-specific)
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        padding_side="left",
        do_resize=False,  # For Video Processing, we do not need to resize the video frames again in the processor
        trust_remote_code=True,
    )
    # Load dataset
    dataset_class = DATASET_DICT[args.dataset]
    annos = dataset_class.load_annos(split=args.split)

    # Sort by video length in descending order
    # 1. balance the video length for each GPU
    # 2. long videos are more likely to cause OOM, so we put them first
    annos.sort(key=lambda x: x["duration"], reverse=True)
    annos = annos[args.index :: args.chunk]

    # Coarse-box: replace each video with a coarse-box mp4 (red border on GT-near frames)
    if args.coarse_box:
        print("[CoarseBox] Generating coarse-box videos (mp4, Qwen timemaker compatible)...")
        cache_dir = args.coarse_box_cache
        for anno in annos:
            span = anno["span"]
            gt = span[0] if isinstance(span[0], (list, tuple)) else span
            anno["video_path"] = _make_coarsebox_video(
                anno["video_path"], gt[0], gt[1], cache_dir,
            )
        print(f"[CoarseBox] Done. Cached in: {cache_dir}")

    # Red-Blue: use pre-generated red+blue border videos
    if args.redblue and getattr(args, "redblue_manifest", ""):
        # manifest 模式: "<video_path>|<gt_start>|<gt_end>" -> 预生成好的红蓝框 mp4
        import json as _js
        _mf = _js.load(open(args.redblue_manifest))
        _hit = _miss = 0
        for anno in annos:
            span = anno["span"]
            gt = span[0] if isinstance(span[0], (list, tuple)) else span
            _k = f"{anno['video_path']}|{float(gt[0]):.2f}|{float(gt[1]):.2f}"
            _p = _mf.get(_k)
            if not _p:
                # 评测时视频走软链目录, 路径前缀和生成时不同 -> 退回按文件名匹配
                _bk = f"{os.path.basename(anno['video_path'])}|{float(gt[0]):.2f}|{float(gt[1]):.2f}"
                _p = _mf.get(_bk)
            # manifest 在共享盘上, 值可能是另一侧挂载点前缀 (/apdcephfs vs /mnt/250T_ceph)
            _cands = [_p] if _p else []
            if _p:
                for _a, _b in (("/apdcephfs/cq_250t_ceph", "/mnt/250T_ceph"),
                               ("/mnt/250T_ceph", "/apdcephfs/cq_250t_ceph")):
                    if _p.startswith(_a):
                        _cands.append(_a.join([_b, _p[len(_a):]]) if False else _b + _p[len(_a):])
            _ok = next((c for c in _cands if c and os.path.exists(c)), None)
            if _ok:
                anno["video_path"] = _ok
                _hit += 1
            else:
                _miss += 1
                print(f"[RedBlue] manifest miss: {_k}")
        print(f"[RedBlue] manifest hit={_hit} miss={_miss} ({args.redblue_manifest})")

    elif args.redblue:
        import hashlib as _hl
        cache_dir = "/dockerdata/zhenjunchen/cache/redblue_videos"
        # Group spans by video for the cache key
        video_spans = {}
        for anno in annos:
            vp = anno["video_path"]
            span = anno["span"]
            gt = span[0] if isinstance(span[0], (list, tuple)) else span
            video_spans.setdefault(vp, []).append((gt[0], gt[1]))
        for anno in annos:
            vp = anno["video_path"]
            span = anno["span"]
            gt = span[0] if isinstance(span[0], (list, tuple)) else span
            all_span_list = sorted(video_spans[vp])
            other_key = "-".join([f"{s[0]:.1f}_{s[1]:.1f}" for s in all_span_list])
            key = _hl.md5(f"{vp}_{gt[0]:.2f}_{gt[1]:.2f}_1.5_{other_key}".encode()).hexdigest()[:16]
            cached = os.path.join(cache_dir, f"rb_{key}.mp4")
            # Fallback to coarse_box if redblue not found
            if os.path.exists(cached):
                anno["video_path"] = cached
            else:
                print(f"[RedBlue] cache miss for {vp}, falling back to coarse_box")
                anno["video_path"] = _make_coarsebox_video(vp, gt[0], gt[1], args.coarse_box_cache)
        print(f"[RedBlue] Done. Cached in: {cache_dir}")

    dataset = GroundingDataset(annos, processor, args)
    data_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        # prefetch_factor is only valid when num_workers > 0; passing it with
        # num_workers=0 raises ValueError in torch>=2.0.
        prefetch_factor=2 if args.num_workers > 0 else None,
        pin_memory=True,
        collate_fn=lambda x: x[0],
    )

    dumps = []
    for data in nncore.ProgressBar(data_loader):
        inputs = data["inputs"].to("cuda", non_blocking=True)
        anno = data["anno"]

        video_path = anno["video_path"]
        query = anno["query"]
        duration = anno["duration"]
        span = anno["span"]  # ground truth time span

        output_ids = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=512,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, output_ids)
        ]
        answers = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        answers = answers[0]

        # For reasoning-style models (e.g. Qwen3.5) that still emit step-by-step
        # reasoning containing time mentions before the final answer, keep only the
        # text from the LAST "The event happens in" onward so the first extracted
        # pair is the final answer rather than a reasoning-step timestamp.
        _mp = args.model_path.lower()
        if "qwen3.5" in _mp or "qwen3_5" in _mp:
            _marker = "the event happens in"
            _pos = answers.lower().rfind(_marker)
            if _pos != -1:
                answers_for_extract = answers[_pos:]
            else:
                answers_for_extract = answers
        else:
            answers_for_extract = answers

        # Parse the answer
        timestamps = extract_time(answers_for_extract)
        if len(timestamps) != 0:
            print(f"Extracted timestamps: {timestamps}")
        else:
            print("No timestamps extracted, answer might be invalid. Answer:", answers)
            timestamps = [[duration + 10, duration + 20]]

        # Round timestamps to units
        unit = getattr(dataset_class, "UNIT", 1.0)
        timestamps = [
            [
                round(start / unit) * unit,
                round(end / unit) * unit,
            ]
            for start, end in timestamps
        ]

        # Save the inference results
        video_name = os.path.basename(video_path)
        if type(span[0]) is list or type(span[0]) is tuple:
            # Single-segment GT: unwrap to [start, end] (backward compatible).
            # Multi-segment GT (e.g. OMTG / MomentSeeker): keep the full list
            # [[s1, e1], [s2, e2], ...] so compute_metrics can take max IoU.
            if len(span) == 1:
                span = span[0]

        dump = {
            f"{video_name}>>>{query}>>>{span}": {
                "timestamps": timestamps,  # the extracted time span prediction from the model
                "answers": answers,  # the full answer from the model
                "duration": duration,  # save the video duration
            }
        }

        print(
            f"video_path: {video_path}, query: {query}, duration: {duration}, "
            f"answer: {answers}, extracted timestamps: {timestamps}"
        )

        dumps.append(dump)

    nncore.dump(dumps, pred_path)

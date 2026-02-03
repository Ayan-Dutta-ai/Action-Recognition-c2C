# """
# Extract frames ONLY for videos listed in split json files (train/val/test).
# Matches C2C preprocessing: ffmpeg scale=-1:256 and %06d.jpg naming.
# """

# import os
# import json
# import argparse
# import threading
# from os.path import join as ospj
# from typing import Optional


# def load_ids_from_json(path: str) -> set:
#     with open(path, "r") as f:
#         items = json.load(f)

#     ids = set()
#     for it in items:
#         if isinstance(it, dict) and "id" in it:
#             ids.add(str(it["id"]))
#         elif isinstance(it, (list, tuple)) and len(it) > 0:
#             ids.add(str(it[0]))
#     return ids


# def find_video_file(video_root: str, vid_id: str, exts: list) -> Optional[str]:
#     for ext in exts:
#         p = ospj(video_root, vid_id + ext)
#         if os.path.exists(p):
#             return p
#     return None


# def extract_one(vid_id: str, cfg):
#     src = find_video_file(cfg.video_root, vid_id, cfg.exts)
#     if src is None:
#         print(f"[WARN] video file not found for id={vid_id}")
#         return

#     out_dir = ospj(cfg.frame_root, vid_id)
#     os.makedirs(out_dir, exist_ok=True)

#     if cfg.skip_existing:
#         try:
#             if any(name.endswith(".jpg") for name in os.listdir(out_dir)):
#                 return
#         except FileNotFoundError:
#             pass

#     cmd = (
#         f'ffmpeg -hide_banner -loglevel error '
#         f'-i "{src}" -threads 1 -vf scale=-1:256 -q:v 0 '
#         f'"{out_dir}/%06d.jpg"'
#     )
#     ret = os.system(cmd)
#     if ret != 0:
#         print(f"[WARN] ffmpeg failed for id={vid_id}")


# def worker(id_list: list, cfg):
#     for vid_id in id_list:
#         extract_one(vid_id, cfg)


# def chunk_into_n(lst: list, n: int) -> list:
#     n = max(1, int(n))
#     return [lst[i::n] for i in range(n)]


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--video_root",
#         type=str,
#         default="/media/sdb_access/20bn-something-something-v2",
#         help="Path to downloaded videos",
#     )
#     parser.add_argument(
#         "--frame_root",
#         type=str,
#         default="/media/sdb_access/Something_something_C2C",
#         help="Output root for extracted frames",
#     )
#     parser.add_argument(
#         "--split_root",
#         type=str,
#         default="/media/sda1_acces/ZSCAR_code/ZSCAR_C2C_PLID/codes/data_split/sth_com/big",
#         help="Folder containing train/val/test jsons",
#     )
#     parser.add_argument("--n_threads", type=int, default=16)
#     parser.add_argument("--skip_existing", action="store_true")
#     parser.add_argument(
#         "--exts",
#         type=str,
#         default=".webm,.mp4,.mkv",
#         help="Comma-separated list of video extensions",
#     )
#     parser.add_argument("--include_ex_test", action="store_true")

#     cfg = parser.parse_args()
#     cfg.exts = [e.strip() for e in cfg.exts.split(",") if e.strip()]

#     if not os.path.exists(cfg.video_root):
#         raise ValueError(f"video_root not found: {cfg.video_root}")

#     os.makedirs(cfg.frame_root, exist_ok=True)

#     ids = set()
#     for name in ["train_pairs.json", "val_pairs.json", "test_pairs.json"]:
#         p = ospj(cfg.split_root, name)
#         if not os.path.exists(p):
#             raise ValueError(f"Missing split file: {p}")
#         ids |= load_ids_from_json(p)

#     if cfg.include_ex_test:
#         ex_p = ospj(cfg.split_root, "ex_test_pairs.json")
#         if os.path.exists(ex_p):
#             ids |= load_ids_from_json(ex_p)

#     ids = sorted(list(ids))
#     print(f"Total unique video ids: {len(ids)}")

#     chunks = chunk_into_n(ids, cfg.n_threads)
#     threads = []
#     for chunk in chunks:
#         if not chunk:
#             continue
#         t = threading.Thread(target=worker, args=(chunk, cfg))
#         t.start()
#         threads.append(t)

#     for t in threads:
#         t.join()

#     print("Done.")


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
"""
Extract frames ONLY for videos listed in split json files (train/val/test).
Adds:cd /media/datastore/shahzad

  1) tqdm progress bar with % and ETA
  2) resume via done_ids.txt checkpoint file

Matches C2C preprocessing: ffmpeg scale=-1:256 and %06d.jpg naming.

Usage:
  python extract_frames_split_only.py
  python extract_frames_split_only.py --n_threads 16 --skip_existing
  python extract_frames_split_only.py --resume
  python extract_frames_split_only.py --resume --skip_existing
"""

import os
import json
import argparse
import threading
from os.path import join as ospj
from typing import Optional, Set, List

from tqdm import tqdm


# ---------------------------
# Helpers
# ---------------------------

def load_ids_from_json(path: str) -> Set[str]:
    with open(path, "r") as f:
        items = json.load(f)

    ids: Set[str] = set()
    for it in items:
        if isinstance(it, dict) and "id" in it:
            ids.add(str(it["id"]))
        elif isinstance(it, (list, tuple)) and len(it) > 0:
            ids.add(str(it[0]))
    return ids


def find_video_file(video_root: str, vid_id: str, exts: List[str]) -> Optional[str]:
    for ext in exts:
        p = ospj(video_root, vid_id + ext)
        if os.path.exists(p):
            return p
    return None


def has_any_jpg(out_dir: str) -> bool:
    if not os.path.isdir(out_dir):
        return False
    try:
        for name in os.listdir(out_dir):
            if name.endswith(".jpg"):
                return True
    except FileNotFoundError:
        return False
    return False


def load_done_ids(done_file: str) -> Set[str]:
    if not os.path.exists(done_file):
        return set()
    done = set()
    with open(done_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(line)
    return done


# ---------------------------
# Thread-safe checkpoint writer
# ---------------------------

class DoneWriter:
    def __init__(self, done_file: str):
        self.done_file = done_file
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(done_file), exist_ok=True)
        # Ensure file exists
        if not os.path.exists(done_file):
            with open(done_file, "w") as _:
                pass

    def mark_done(self, vid_id: str):
        # Append one id per line, thread-safe
        with self.lock:
            with open(self.done_file, "a") as f:
                f.write(str(vid_id) + "\n")


# ---------------------------
# Extraction
# ---------------------------

def extract_one(vid_id: str, cfg) -> bool:
    """
    Returns True if considered 'done' (either extracted now or already exists),
    False if failed due to missing video or ffmpeg error.
    """
    out_dir = ospj(cfg.frame_root, vid_id)

    # If resume/skip_existing is enabled, skip if frames already exist
    if cfg.skip_existing and has_any_jpg(out_dir):
        return True

    src = find_video_file(cfg.video_root, vid_id, cfg.exts)
    if src is None:
        if cfg.verbose:
            print(f"[WARN] video file not found for id={vid_id}")
        return False

    os.makedirs(out_dir, exist_ok=True)

    cmd = (
        f'ffmpeg -hide_banner -loglevel error '
        f'-i "{src}" -threads 1 -vf scale=-1:256 -q:v 0 '
        f'"{out_dir}/%06d.jpg"'
    )
    ret = os.system(cmd)
    if ret != 0:
        if cfg.verbose:
            print(f"[WARN] ffmpeg failed for id={vid_id} (exit={ret})")
        return False

    # sanity: if ffmpeg "succeeded" but produced no jpgs, treat as failure
    if not has_any_jpg(out_dir):
        if cfg.verbose:
            print(f"[WARN] ffmpeg produced no jpgs for id={vid_id}")
        return False

    return True


def chunk_into_n(lst: List[str], n: int) -> List[List[str]]:
    n = max(1, int(n))
    return [lst[i::n] for i in range(n)]


def worker(chunk: List[str], cfg, pbar: tqdm, done_writer: DoneWriter):
    for vid_id in chunk:
        ok = extract_one(vid_id, cfg)

        # If we extracted successfully OR we skipped due to existing jpgs,
        # mark done to support resume.
        if ok and cfg.resume:
            done_writer.mark_done(vid_id)

        # Always advance progress bar for attempted items
        pbar.update(1)


# ---------------------------
# Main
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_root",
        type=str,
        default="/media/sdb_access/epic_to_c2c/clips",
        help="Path to downloaded videos",
    )
    parser.add_argument(
        "--frame_root",
        type=str,
        default="/home/shahzaa/Epick_kitchen_C2C",
        help="Output root for extracted frames",
    )
    parser.add_argument(
        "--split_root",
        type=str,
        default="/media/sdb_access/epic_to_c2c/split_strict",
        help="Folder containing train_pairs.json/val_pairs.json/test_pairs.json",
    )
    parser.add_argument("--n_threads", type=int, default=16)
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip extraction if output folder already contains jpgs")
    parser.add_argument(
        "--exts",
        type=str,
        default=".webm,.mp4,.mkv",
        help="Comma-separated list of video extensions to try",
    )
    parser.add_argument("--include_ex_test", action="store_true",
                        help="Also include ex_test_pairs.json if present")
    parser.add_argument("--resume", action="store_true",
                        help="Resume using frame_root/done_ids.txt checkpoint")
    parser.add_argument("--verbose", action="store_true",
                        help="Print warnings for missing/failed videos")

    cfg = parser.parse_args()
    cfg.exts = [e.strip() for e in cfg.exts.split(",") if e.strip()]

    if not os.path.exists(cfg.video_root):
        raise ValueError(f"video_root not found: {cfg.video_root}")
    os.makedirs(cfg.frame_root, exist_ok=True)

    # Collect ids from splits
    ids = set()
    for name in ["train_pairs.json", "val_pairs.json", "test_pairs.json"]:
        p = ospj(cfg.split_root, name)
        if not os.path.exists(p):
            raise ValueError(f"Missing split file: {p}")
        ids |= load_ids_from_json(p)

    if cfg.include_ex_test:
        ex_p = ospj(cfg.split_root, "ex_test_pairs.json")
        if os.path.exists(ex_p):
            ids |= load_ids_from_json(ex_p)

    ids = sorted(list(ids))

    # Resume logic
    done_file = ospj(cfg.frame_root, "done_ids.txt")
    done_writer = DoneWriter(done_file)

    if cfg.resume:
        done_ids = load_done_ids(done_file)
        # Only keep ids not already done
        ids = [i for i in ids if i not in done_ids]

    total = len(ids)
    print(f"To process (after resume filter): {total}")
    print(f"video_root: {cfg.video_root}")
    print(f"frame_root: {cfg.frame_root}")
    print(f"split_root: {cfg.split_root}")
    print(f"threads: {cfg.n_threads} | skip_existing={cfg.skip_existing} | resume={cfg.resume}")
    print(f"extensions tried: {cfg.exts}")
    if cfg.resume:
        print(f"checkpoint file: {done_file}")

    if total == 0:
        print("Nothing to do. Exiting.")
        return

    chunks = chunk_into_n(ids, cfg.n_threads)

    # Shared tqdm progress bar across threads
    pbar = tqdm(total=total, desc="Extracting", unit="video", dynamic_ncols=True)

    threads = []
    for chunk in chunks:
        if not chunk:
            continue
        t = threading.Thread(target=worker, args=(chunk, cfg, pbar, done_writer))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    pbar.close()
    print("Done.")


if __name__ == "__main__":
    main()

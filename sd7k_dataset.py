"""Streaming ZIP cache builder, anti-leakage target-page grouping, and SD7K 4-ch Hybrid dataset."""

import json
import os
import random
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from src.classical_prior import apply_synthetic_shadow, compute_illumination_prior, compute_pseudo_shadow_mask
except ImportError:
    from classical_prior import apply_synthetic_shadow, compute_illumination_prior, compute_pseudo_shadow_mask

DEFAULT_SD7K_ZIP = os.environ.get(
    "SD7K_ZIP_PATH",
    r"C:\Users\LENOVO\Desktop\Desktop Document\KULIAH Pengolahan Citra dan Visi Komputer\FP\train-test\SD7K.zip",
)
DEFAULT_SD7K_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_sd7k_640")
DEFAULT_SD7K_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_sd7k_hybrid")

_WORKER_ZF: zipfile.ZipFile | None = None
_WORKER_CACHE_DIR: str = ""
_WORKER_CACHE_SIZE: int = 640


def _collect_zip_pairs(zf: zipfile.ZipFile, split_name: str) -> Tuple[List[str], Dict[str, zipfile.ZipInfo]]:
    """Return sorted matched filenames for split_name ('train' or 'test') plus target ZipInfos."""
    in_prefix = f"{split_name}/input/"
    tg_prefix = f"{split_name}/target/"
    in_names = set()
    tg_infos: Dict[str, zipfile.ZipInfo] = {}

    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if not name.lower().endswith(".png"):
            continue
        if name.startswith(in_prefix):
            in_names.add(name[len(in_prefix):])
        elif name.startswith(tg_prefix):
            tg_infos[name[len(tg_prefix):]] = info

    matched = sorted(in_names & set(tg_infos.keys()))
    return matched, tg_infos


def build_sd7k_split(
    zip_path: str = DEFAULT_SD7K_ZIP,
    val_groups_count: int = 30,
    seed: int = 42,
    summary_path: str | None = None,
) -> Tuple[List[str], List[str], List[str], dict]:
    """
    Group SD7K train pairs by unique target page signature (file_size, CRC)
    so shadow variants of the same clean document never leak across train and val.
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        train_matched, tg_infos = _collect_zip_pairs(zf, "train")
        test_matched, _ = _collect_zip_pairs(zf, "test")

    groups: Dict[str, List[str]] = defaultdict(list)
    for fname in train_matched:
        info = tg_infos[fname]
        key = f"{info.file_size}_{info.CRC:08x}"
        groups[key].append(fname)

    group_keys = sorted(groups.keys())
    if val_groups_count >= len(group_keys):
        raise ValueError(f"val_groups_count={val_groups_count} >= total groups {len(group_keys)}")

    rng = random.Random(seed)
    shuffled_keys = list(group_keys)
    rng.shuffle(shuffled_keys)

    val_keys = set(shuffled_keys[:val_groups_count])
    train_keys = set(shuffled_keys[val_groups_count:])
    assert len(val_keys & train_keys) == 0, "Train/val group overlap detected!"

    train_files = sorted(fn for k in train_keys for fn in groups[k])
    val_files = sorted(fn for k in val_keys for fn in groups[k])
    assert len(set(train_files) & set(val_files)) == 0, "Train/val file overlap detected!"

    summary = {
        "zip_path": zip_path,
        "seed": seed,
        "total_train_matched": len(train_matched),
        "total_test_matched": len(test_matched),
        "total_unique_target_docs": len(group_keys),
        "train_groups_count": len(train_keys),
        "val_groups_count": len(val_keys),
        "train_images_count": len(train_files),
        "val_images_count": len(val_files),
        "test_images_count": len(test_matched),
        "val_group_keys": sorted(val_keys),
    }

    if summary_path:
        os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return train_files, val_files, test_matched, summary


def find_test_train_target_overlaps(zip_path: str = DEFAULT_SD7K_ZIP) -> dict:
    """Audit SD7K official test split vs train split using zero-cost ZIP target (size, CRC) keys."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        train_matched, train_tg_infos = _collect_zip_pairs(zf, "train")
        test_matched, test_tg_infos = _collect_zip_pairs(zf, "test")

    train_keys = {f"{train_tg_infos[f].file_size}_{train_tg_infos[f].CRC:08x}" for f in train_matched}
    clean_test: List[str] = []
    overlapping_test: List[str] = []
    for fname in test_matched:
        info = test_tg_infos[fname]
        key = f"{info.file_size}_{info.CRC:08x}"
        if key in train_keys:
            overlapping_test.append(fname)
        else:
            clean_test.append(fname)

    return {
        "total_test": len(test_matched),
        "clean_test_count": len(clean_test),
        "overlapping_test_count": len(overlapping_test),
        "clean_test_files": clean_test,
        "overlapping_test_files": overlapping_test,
    }


def _cache_paths(cache_dir: str, split_subdir: str, fname: str) -> Tuple[str, str, str]:
    stem = os.path.splitext(fname)[0]
    base = os.path.join(cache_dir, split_subdir)
    return (
        os.path.join(base, "input", f"{stem}.jpg"),
        os.path.join(base, "target", f"{stem}.jpg"),
        os.path.join(base, "prior", f"{stem}.png"),
    )


def _is_cached(paths: Tuple[str, str, str]) -> bool:
    return all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in paths)


def _init_zip_worker(zip_path: str, cache_dir: str, cache_size: int) -> None:
    global _WORKER_ZF, _WORKER_CACHE_DIR, _WORKER_CACHE_SIZE
    cv2.setNumThreads(1)
    _WORKER_ZF = zipfile.ZipFile(zip_path, "r")
    _WORKER_CACHE_DIR = cache_dir
    _WORKER_CACHE_SIZE = cache_size


def _process_cache_item(item: Tuple[str, str]) -> str:
    split_subdir, fname = item
    assert _WORKER_ZF is not None
    out_in, out_tg, out_pr = _cache_paths(_WORKER_CACHE_DIR, split_subdir, fname)

    in_bytes = _WORKER_ZF.read(f"{split_subdir}/input/{fname}")
    tg_bytes = _WORKER_ZF.read(f"{split_subdir}/target/{fname}")

    in_bgr = cv2.imdecode(np.frombuffer(in_bytes, np.uint8), cv2.IMREAD_COLOR)
    tg_bgr = cv2.imdecode(np.frombuffer(tg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if in_bgr is None or tg_bgr is None:
        raise RuntimeError(f"Failed to decode PNG from zip: {split_subdir}/{fname}")

    sz = (_WORKER_CACHE_SIZE, _WORKER_CACHE_SIZE)
    in_640 = cv2.resize(in_bgr, sz, interpolation=cv2.INTER_AREA)
    tg_640 = cv2.resize(tg_bgr, sz, interpolation=cv2.INTER_AREA)

    in_rgb_640 = cv2.cvtColor(in_640, cv2.COLOR_BGR2RGB)
    prior_640 = compute_illumination_prior(in_rgb_640, ref_size=_WORKER_CACHE_SIZE)
    prior_u8 = (np.clip(prior_640, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    # Atomic write via temp suffix isn't needed inside non-overlapping per-stem workers,
    # but write prior last so _is_cached stays safe on interruption.
    cv2.imwrite(out_in, in_640, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(out_tg, tg_640, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(out_pr, prior_u8)
    return f"{split_subdir}/{fname}"


def prepare_sd7k_cache(
    zip_path: str,
    train_val_files: List[str],
    test_files: List[str],
    cache_dir: str = DEFAULT_SD7K_CACHE_DIR,
    cache_size: int = 640,
    max_workers: int = 6,
) -> str:
    """Stream SD7K.zip directly into 640x640 (input JPG, target JPG, prior PNG) cache."""
    for sub in ("train", "test"):
        for folder in ("input", "target", "prior"):
            os.makedirs(os.path.join(cache_dir, sub, folder), exist_ok=True)

    pending: List[Tuple[str, str]] = []
    for fname in train_val_files:
        if not _is_cached(_cache_paths(cache_dir, "train", fname)):
            pending.append(("train", fname))
    for fname in test_files:
        if not _is_cached(_cache_paths(cache_dir, "test", fname)):
            pending.append(("test", fname))

    total = len(train_val_files) + len(test_files)
    if not pending:
        print(f"[Cache] All {total} SD7K pairs already cached at {cache_dir}", flush=True)
        return cache_dir

    print(
        f"[Cache] Building {len(pending)}/{total} SD7K {cache_size}x{cache_size} pairs "
        f"using {max_workers} workers from {zip_path} ...",
        flush=True,
    )
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_zip_worker,
        initargs=(zip_path, cache_dir, cache_size),
    ) as ex:
        futures = [ex.submit(_process_cache_item, item) for item in pending]
        for fut in as_completed(futures):
            _ = fut.result()
            done += 1
            if done % 500 == 0 or done == len(pending):
                elapsed = time.perf_counter() - t0
                rate = done / max(1e-6, elapsed)
                eta_s = (len(pending) - done) / max(1e-6, rate)
                print(
                    f"[Cache] {done}/{len(pending)} ({rate:.1f} img/s, elapsed={elapsed:.1f}s, eta={eta_s:.0f}s)",
                    flush=True,
                )

    return cache_dir


class SD7KHybridDataset(Dataset):
    """Cached SD7K 4-channel Hybrid dataset: input=[R, G, B, Prior_PCD], target=[R, G, B], mask=pseudo."""

    def __init__(
        self,
        filenames: List[str],
        cache_dir: str = DEFAULT_SD7K_CACHE_DIR,
        split_subdir: str = "train",
        work_size: int = 512,
        is_train: bool = True,
        seed: int = 42,
        synth_prob: float = 0.0,
    ):
        self.filenames = list(filenames)
        self.cache_dir = cache_dir
        self.split_subdir = split_subdir
        self.work_size = work_size
        self.is_train = is_train
        self.seed = seed
        self.synth_prob = synth_prob
        self._rng: np.random.Generator | None = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker_id = info.id if info is not None else 0
            self._rng = np.random.default_rng(self.seed + worker_id * 1009)
        return self._rng

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        fname = self.filenames[idx]
        p_in, p_tg, p_pr = _cache_paths(self.cache_dir, self.split_subdir, fname)

        inp_bgr = cv2.imread(p_in, cv2.IMREAD_COLOR)
        tgt_bgr = cv2.imread(p_tg, cv2.IMREAD_COLOR)
        pri_u8 = cv2.imread(p_pr, cv2.IMREAD_GRAYSCALE)
        if inp_bgr is None or tgt_bgr is None or pri_u8 is None:
            raise RuntimeError(f"Missing cached SD7K triplet for {self.split_subdir}/{fname}")

        inp = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tgt = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pri = pri_u8.astype(np.float32) / 255.0

        h, w = inp.shape[:2]
        ws = self.work_size

        if self.is_train:
            rng = self._get_rng()
            if h >= ws and w >= ws:
                y0 = int(rng.integers(0, h - ws + 1)) if h > ws else 0
                x0 = int(rng.integers(0, w - ws + 1)) if w > ws else 0
                inp = inp[y0:y0 + ws, x0:x0 + ws]
                tgt = tgt[y0:y0 + ws, x0:x0 + ws]
                pri = pri[y0:y0 + ws, x0:x0 + ws]
            else:
                inp = cv2.resize(inp, (ws, ws), interpolation=cv2.INTER_AREA)
                tgt = cv2.resize(tgt, (ws, ws), interpolation=cv2.INTER_AREA)
                pri = cv2.resize(pri, (ws, ws), interpolation=cv2.INTER_AREA)

            if rng.random() < 0.5:
                inp = inp[:, ::-1].copy()
                tgt = tgt[:, ::-1].copy()
                pri = pri[:, ::-1].copy()
            if rng.random() < 0.5:
                inp = inp[::-1, :].copy()
                tgt = tgt[::-1, :].copy()
                pri = pri[::-1, :].copy()
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                inp = np.rot90(inp, k_rot).copy()
                tgt = np.rot90(tgt, k_rot).copy()
                pri = np.rot90(pri, k_rot).copy()

            # Pure multiplicative exposure jitter preserves the illumination ratio prior
            if rng.random() < 0.5:
                alpha = float(rng.uniform(0.92, 1.08))
                inp = np.clip(inp * alpha, 0.0, 1.0)
                tgt = np.clip(tgt * alpha, 0.0, 1.0)

            if self.synth_prob > 0.0 and rng.random() < self.synth_prob:
                base_img = tgt if rng.random() < 0.5 else inp
                inp = apply_synthetic_shadow(base_img, rng)
                pri = compute_illumination_prior(inp, ref_size=640)
        else:
            if (h, w) != (ws, ws):
                inp = cv2.resize(inp, (ws, ws), interpolation=cv2.INTER_AREA)
                tgt = cv2.resize(tgt, (ws, ws), interpolation=cv2.INTER_AREA)
                pri = cv2.resize(pri, (ws, ws), interpolation=cv2.INTER_AREA)

        mask = compute_pseudo_shadow_mask(inp, tgt)
        inp_4ch = np.concatenate([inp, pri[..., None]], axis=2)

        x_t = torch.from_numpy(inp_4ch.transpose(2, 0, 1).copy())
        y_t = torch.from_numpy(tgt.transpose(2, 0, 1).copy())
        m_t = torch.from_numpy(mask[None, ...].copy())

        return {"input": x_t, "target": y_t, "mask": m_t, "name": fname}

#!/usr/bin/env python3
"""Make DART detection mattes for Advanced Dirt Removal (offline, optional).

DART (Jastrzebski, Kozlowski, Adamczewski, "DART: A Degradation-Aware Recurrent
Transformer for Archival Film Restoration", ACCV 2026, MIT licence) predicts a
soft defect mask for every frame. This tool runs the official DART code from a
separate checkout at the pinned commit, keeps only those masks, and writes them
as frame-keyed mattes that the effect's "DART detection" option reads in place
of its own detection. ADR still does the repair (its motion-compensated fill
from neighbouring frames); DART's restored picture is not used.

Nothing here is part of the plugin. It runs in DART's own Python environment
(PyTorch, OpenCV, Hydra). It downloads nothing: pass the official weights,
which are checked against their published SHA-256.

  # once, in a DART checkout at the pinned commit (DART's own instructions)
  git clone https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer.git DART
  git -C DART checkout e17b95cee2c27ded7642f8f158baaab0e8a00e8c
  (cd DART && uv sync && uv run python scripts/download_weights.py)

  # per shot: a folder of frames (PNG/TIFF/JPEG, numbered), same size as the
  # frames the effect receives
  uv run --project DART python tools/dart_masks.py --dart DART \
      --weights DART/pretrained_models/dart.safetensors \
      --input shot_frames/ --output shot_dart_mattes/

Output (see docs/DART.md):
  <output>/frame-<N>.pgm   binary PGM, rows top-down, sample = round(p * maxval)
                           with p DART's defect probability (0 clean, 1 damaged)
  <output>/dart_masks.json provenance, rewritten on every run
N is the number in the frame's file name plus --frame-offset.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# The official DART code this tool was written against (upstream main,
# 2026-12). Masks are taken exactly as its scripts/inference.py --save-masks
# assembles them.
DART_COMMIT = 'e17b95cee2c27ded7642f8f158baaab0e8a00e8c'
DART_REPOSITORY = 'https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer'
# Published SHA-256 of the official weights (DART scripts/download_weights.py).
WEIGHTS_SHA256 = {
    '.safetensors': 'd78a388c76ffb2d71cd0fee55f44e3dde695112a40c540a7b67cc0590cfa73d3',
    '.pth': 'dcdb10f4a9b047af557eb415a6999c9ea0258c252807c18e368e5a2100926010',
}
# DART's evaluation windowing (scripts/test.py and scripts/inference.py defaults).
CHUNK_SIZE, STRIDE = 7, 3
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}  # as DART reads them
MANIFEST = 'dart_masks.json'
WRITING = '.dart-writing'
FORMAT = 'adr-dart-mattes/1'


# ---- Provenance ------------------------------------------------------------
def git_head(repo: Path) -> str | None:
    """Commit checked out in repo, read from .git without running git (None if unknown)."""
    git = repo / '.git'
    if git.is_file():  # worktree or submodule: "gitdir: <path>"
        text = git.read_text(encoding='utf-8').strip()
        if not text.startswith('gitdir:'):
            return None
        git = (repo / text[len('gitdir:'):].strip()).resolve()
    if not (git / 'HEAD').is_file():
        return None
    common = git
    if (git / 'commondir').is_file():
        common = (git / (git / 'commondir').read_text(encoding='utf-8').strip()).resolve()
    head = (git / 'HEAD').read_text(encoding='utf-8').strip()
    if not head.startswith('ref:'):
        return head if re.fullmatch(r'[0-9a-f]{40}', head) else None
    ref = head[len('ref:'):].strip()
    for base in (git, common):
        if (base / ref).is_file():
            return (base / ref).read_text(encoding='utf-8').strip()
    packed = common / 'packed-refs'
    if packed.is_file():
        for line in packed.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_dart(repo: Path, allow_unpinned: bool) -> str:
    if not (repo / 'scripts' / 'inference.py').is_file():
        raise ValueError(f'{repo} is not a DART checkout (scripts/inference.py is missing)')
    commit = git_head(repo)
    if commit != DART_COMMIT and not allow_unpinned:
        raise ValueError(f'DART checkout is at {commit or "an unknown commit"}, not the pinned {DART_COMMIT}. '
                         f'Check it out (git -C {repo} checkout {DART_COMMIT}) or pass --allow-unpinned.')
    return commit or 'unknown'


def check_weights(path: Path) -> str:
    expected = WEIGHTS_SHA256.get(path.suffix)
    if expected is None:
        raise ValueError(f'{path}: use the official dart.safetensors or dart.pth')
    if not path.is_file():
        raise ValueError(f'{path}: not found (download it with DART\'s scripts/download_weights.py)')
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f'{path}: SHA-256 {digest} is not the official {expected}')
    return digest


# ---- Frames ------------------------------------------------------------------
def frame_number(stem: str) -> int:
    """The last run of digits in a file name stem: 'A001C003.0086400' -> 86400."""
    digits = re.findall(r'\d+', stem)
    if not digits:
        raise ValueError(f'{stem}: no frame number in the file name')
    return int(digits[-1])


def list_frames(folder: Path) -> list[tuple[int, Path]]:
    """Numbered image files in frame order; gaps and duplicate numbers are refused."""
    if not folder.is_dir():
        raise ValueError(f'{folder}: not a folder of frames')
    frames = sorted((frame_number(p.stem), p) for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(frames) < 2:
        raise ValueError(f'{folder}: DART needs at least two frames')
    for (a, pa), (b, pb) in zip(frames, frames[1:]):
        if a == b:
            raise ValueError(f'frame {a} appears twice ({pa.name}, {pb.name})')
        if b != a + 1:
            raise ValueError(f'frames {a + 1}..{b - 1} are missing: DART works on consecutive frames')
    return frames


def read_frame(path: Path):
    """RGB uint8, read exactly as DART's scripts/inference.py reads a frame folder."""
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f'Could not read {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---- DART ----------------------------------------------------------------------
def run_chunks(source, chunk_size: int, stride: int, infer):
    """Yield (key, mask) per frame with DART's sliding temporal window.

    A transcription of the chunk plan in DART's scripts/inference.py: the first
    window commits all its frames, later windows only the newly advanced tail.
    source yields (key, image); infer(list of images) returns one mask per image.
    """
    if not 0 < stride <= chunk_size:
        raise ValueError('stride must be in [1, chunk size]')
    overlap = chunk_size - stride
    source = iter(source)
    buffer: list = []
    start, exhausted = 0, False
    while True:
        while not exhausted and len(buffer) < chunk_size:
            try:
                buffer.append(next(source))
            except StopIteration:
                exhausted = True
        end = start + min(chunk_size, len(buffer))
        commit_start = 0 if start == 0 else min(end, start + overlap)
        if commit_start < end:
            window = buffer[:end - start]
            if len(window) < 2:
                raise ValueError('DART needs a clip of at least 2 frames.')
            masks = infer([image for _, image in window])
            if len(masks) != len(window):
                raise RuntimeError('DART returned the wrong number of masks')
            for t in range(commit_start - start, end - start):
                yield window[t][0], masks[t]
        if exhausted and end >= start + len(buffer):
            break
        buffer = buffer[stride:]
        start += stride


def make_infer(dart: Path, weights: Path, device_name: str):
    """infer(frames) -> (T, H, W) float32 soft masks, from the official DART code."""
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location('dart_inference', dart / 'scripts' / 'inference.py')
    inference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inference)  # puts the DART checkout on sys.path itself
    device = torch.device(device_name if device_name != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    net = inference.load_dart(weights, 'train', device)

    @torch.no_grad()
    def infer(frames):
        clip = np.stack([inference.NORMALIZE(image=frame)['image'] for frame in frames])
        x = torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0).to(device)  # (1, T, 3, H, W) in [-1, 1]
        x_padded, pad = inference.pad_to_divisor(x)
        net(x_padded)  # the forward pass caches the MaskNet gate logits
        masks = inference.assemble_masks(net, x.shape[1])
        if masks is None:
            raise RuntimeError('DART produced no gate masks (expose_gate_mask_logits must be true)')
        return inference.unpad(masks, pad)[0, :, 0].float().cpu().numpy()

    return infer, str(device)


# ---- Mattes ----------------------------------------------------------------------
def pgm_bytes(mask, bits: int) -> bytes:
    """Binary PGM, rows top-down. 8 bits quantize exactly as DART's saved masks
    ((p * 255).round()); 16 bits are big-endian (Netpbm)."""
    import numpy as np
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim != 2 or not np.all(np.isfinite(m)):
        raise ValueError('a mask is one finite plane')
    maxval = {8: 255, 16: 65535}[bits]
    samples = (np.clip(m, 0.0, 1.0) * maxval).round()
    data = samples.astype('>u2' if bits == 16 else np.uint8).tobytes()
    return b'P5\n%d %d\n%d\n' % (m.shape[1], m.shape[0], maxval) + data


def write_atomic(path: Path, data: bytes):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as f:
            f.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_output(folder: Path, overwrite: bool, planned: set[int]):
    """Never mixes runs: existing mattes are only replaced (--overwrite) when this run rewrites every one."""
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob('frame-*.pgm'))
    if (existing or (folder / MANIFEST).exists()) and not overwrite:
        raise ValueError(f'{folder} already holds mattes; pass --overwrite to replace them, or use a new folder')
    names = {f'frame-{n}.pgm' for n in planned}
    others = [p.name for p in existing if p.name not in names]
    if others:
        raise ValueError(f'{folder} holds mattes this run would not replace ({others[0]} and {len(others) - 1} more); '
                         'use a new folder')
    # Readers refuse partially written sets; an interrupted export stays marked.
    try:
        with (folder / WRITING).open('x', encoding='utf-8') as marker:
            marker.write('DART export not yet complete\n')
    except FileExistsError as exc:
        raise ValueError(f'{folder}: an export is still running or was interrupted; use a new folder') from exc
    # A changed manifest invalidates every clean the effect keyed to the old one.
    (folder / MANIFEST).unlink(missing_ok=True)


def produce(frames, output: Path, infer, *, offset: int, bits: int, chunk_size: int, stride: int,
            provenance: dict, read=None, log=print) -> dict:
    """frames: [(number, path)] in order. Writes frame-<number + offset>.pgm and the manifest."""
    if read is None:
        read = read_frame
    geometry = None

    def source():
        nonlocal geometry
        for number, path in frames:
            image = read(path)
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f'{path}: expected an RGB picture')
            if geometry is None:
                geometry = image.shape[:2]
                if min(geometry) < 64:
                    raise ValueError(f'{path}: DART needs frames of at least 64x64 pixels')
            elif image.shape[:2] != geometry:
                raise ValueError(f'{path}: {image.shape[1]}x{image.shape[0]} differs from the first frame '
                                 f'{geometry[1]}x{geometry[0]}')
            yield number, image

    written = []
    for number, mask in run_chunks(source(), chunk_size, stride, infer):
        if tuple(mask.shape) != tuple(geometry):
            raise RuntimeError(f'frame {number}: DART mask is {mask.shape}, the frame {geometry}')
        write_atomic(output / f'frame-{number + offset}.pgm', pgm_bytes(mask, bits))
        written.append(number + offset)
        if len(written) % 25 == 0:
            log(f'  {len(written)}/{len(frames)} mattes')
    if written != [number + offset for number, _ in frames]:
        raise RuntimeError('not every frame received a matte')
    manifest = {
        'format': FORMAT,
        'run_id': uuid.uuid4().hex,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'width': int(geometry[1]), 'height': int(geometry[0]),
        'first_frame': written[0], 'last_frame': written[-1], 'count': len(written),
        'frame_offset': offset, 'bits': bits, 'chunk_size': chunk_size, 'stride': stride,
        'orientation': 'rows top-down (row 0 is the top of the picture)',
        'values': 'round(p * maxval); p = DART soft defect probability, the mean of the forward and '
                  'backward MaskNet gates where both exist (scripts/inference.py assemble_masks)',
        **provenance,
    }
    write_atomic(output / MANIFEST, (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode('utf-8'))
    log(f'Wrote {len(written)} mattes (frames {written[0]}..{written[-1]}) to {output}')
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--dart', type=Path, required=True, help='DART checkout (at the pinned commit)')
    p.add_argument('--weights', type=Path, required=True, help='official dart.safetensors or dart.pth')
    p.add_argument('--input', type=Path, required=True, help='folder of numbered frames')
    p.add_argument('--output', type=Path, required=True, help='matte folder for the effect')
    p.add_argument('--frame-offset', type=int, default=0, help='added to the file-name frame number (default 0)')
    p.add_argument('--bits', type=int, choices=(8, 16), default=8, help='8 (as DART saves masks) or 16')
    p.add_argument('--device', default='auto', help='auto, cuda, cuda:1, mps or cpu')
    p.add_argument('--chunk-size', type=int, default=CHUNK_SIZE, help=f'temporal window (DART default {CHUNK_SIZE})')
    p.add_argument('--stride', type=int, default=STRIDE, help=f'window stride (DART default {STRIDE})')
    p.add_argument('--allow-unpinned', action='store_true', help='accept a DART checkout at another commit')
    p.add_argument('--overwrite', action='store_true', help='replace mattes already in --output')
    a = p.parse_args(argv)
    try:
        if not 0 < a.stride <= a.chunk_size:
            raise ValueError('--stride must be in [1, --chunk-size]')
        commit = check_dart(a.dart.resolve(), a.allow_unpinned)
        weights_sha = check_weights(a.weights)
        frames = list_frames(a.input)
        prepare_output(a.output, a.overwrite, {number + a.frame_offset for number, _ in frames})
        infer, device = make_infer(a.dart.resolve(), a.weights, a.device)
        print(f'DART {commit[:12]} on {device}: {len(frames)} frames {frames[0][0]}..{frames[-1][0]} -> {a.output}')
        produce(frames, a.output, infer, offset=a.frame_offset, bits=a.bits, chunk_size=a.chunk_size,
                stride=a.stride, provenance={
                    'dart_repository': DART_REPOSITORY, 'dart_commit': commit,
                    'dart_commit_pinned': commit == DART_COMMIT, 'weights_file': a.weights.name,
                    'weights_sha256': weights_sha, 'device': device})
        (a.output / WRITING).unlink()
    except (ValueError, OSError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())

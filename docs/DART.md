# DART detection (experimental)

**DART detection** lets the defect masks of the DART model decide *what* Advanced
Dirt Removal repairs. *How* it repairs does not change: every marked pixel is
filled from the motion-compensated neighbouring frames by the same engine as
always. DART's own restored picture is never used.

It is off by default. With it off, nothing in the effect, the engine or its
output changes.

DART: M. Jastrzębski, W. Kozłowski, K. Adamczewski, *DART: A Degradation-Aware
Recurrent Transformer for Archival Film Restoration*, ACCV 2026.
[Code](https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer),
[paper](https://arxiv.org/abs/2607.21219).

## How it fits together

1. **Offline, once per shot:** `tools/dart_masks.py` runs the official DART code
   on the shot's frames and writes one matte per frame.
2. **In the effect:** turn on **DART detection** and choose the matte folder.
   Each frame reads its own matte; there is no machine learning inside the plugin.

The two halves only share files, so the DART dependencies (PyTorch, OpenCV,
Hydra, about 2 GB) never enter the OFX bundle, and the plugin never downloads
anything.

## 1. Make the mattes

DART needs its own checkout and Python environment. Use the pinned commit; the
tool refuses another one unless you pass `--allow-unpinned`.

```sh
git clone https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer.git DART
git -C DART checkout e17b95cee2c27ded7642f8f158baaab0e8a00e8c
cd DART && uv sync && uv run python scripts/download_weights.py && cd ..
```

`download_weights.py` is DART's own script (52 MB, SHA-256 checked). ADR never
fetches or commits the weights; `dart_masks.py` checks the file you pass against
the same published SHA-256.

Export the shot as numbered frames (PNG, TIFF or JPEG, read 8-bit RGB exactly as
DART reads them) **at the same pixel size as the frames the effect receives**.
DART was trained on display-referred pictures, so export a viewing transform
(for example Rec.709), not Cineon log or scene-linear. The colour of this export
only affects what DART sees; the effect still repairs the original pixels.

```sh
uv run --project DART python tools/dart_masks.py \
    --dart DART --weights DART/pretrained_models/dart.safetensors \
    --input /path/to/shot_frames --output /path/to/shot_dart_mattes
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--frame-offset N` | 0 | Added to the number in each file name to name its matte. |
| `--bits 8\|16` | 8 | 8 quantizes exactly as DART saves masks; 16 keeps more precision. |
| `--device` | auto | `cuda`, `cuda:1`, `mps` or `cpu` (slow, but it works). |
| `--chunk-size`, `--stride` | 7, 3 | DART's evaluation windowing; lower the chunk size if the GPU runs out of memory. |
| `--overwrite` | off | Replace an earlier run's mattes (only when this run rewrites every one of them). |

The frame folder must hold consecutive numbers (the last digits in each file
name); gaps and duplicates are refused, because DART propagates through time.
Use at least two frames. Very small inputs can produce invalid masks in the upstream model; the exporter refuses non-finite masks rather than writing them as blank. For a first pilot, export at the native frame resolution.

### Matte files

`<folder>/frame-<N>.pgm`, with N = file-name number + `--frame-offset`.

- **Format:** binary PGM (Netpbm `P5`), one grey sample per pixel, maxval 255
  (8-bit) or 65535 (16-bit, most significant byte first). Any image viewer that
  reads PGM shows them: bright is damage.
- **Orientation:** rows top-down. Row 0 is the top of the picture, as in the
  frame files and as DART writes its masks. The effect maps them to the host's
  image itself; never flip them.
- **Values:** `round(p × maxval)`, where p is DART's soft defect probability in
  [0, 1]: the sigmoid of its MaskNet gate, averaged over the forward and
  backward passes where both exist. This is exactly the mask of DART's
  `scripts/inference.py --save-masks`.
- **Geometry:** identical to the frame. Mattes are never scaled, cropped or
  padded; a matte of another size fails the render.

`dart_masks.json` records the DART commit, the weights SHA-256, the frame range,
size, bit depth and windowing, plus a run id. It is rewritten by every run, and
the effect includes it in its cache keys, so regenerated mattes are always
picked up. While an export runs, the folder holds `.dart-writing`; the effect
refuses a folder with that file (an interrupted export), and the tool refuses
to write into it again. Use a new output folder if the export was interrupted.

Mattes depend on the frames DART saw together: DART propagates through each
7-frame window, so a different first frame changes mattes near the window
boundaries. Make the mattes once for the whole shot and keep them; the effect
then gives the same result for a frame whatever order frames are rendered in.

## 2. Use them in the effect

**DART detection (experimental)** group, under the cleaning controls:

| Control | Default | Meaning |
| --- | --- | --- |
| DART detection | Off | On: the matte of each frame replaces the effect's own detection. |
| DART matte folder | empty | The `--output` folder of `dart_masks.py`. On render farms (Baselight), a path every render node can read. |
| Frame offset | 0 | Added to the host frame number to find the matte: matte N = host frame + offset. |
| Threshold | 0.5 | Pixels with a DART probability at least this are repaired. |
| Grow (px) | 1 | Widens the thresholded matte to cover the soft edges of each defect (square neighbourhood). |

Before applying this to a shot, inspect the matte or use **Red difference**. On the synthetic test, a conservative threshold of 0.90 excluded the low-confidence background while retaining the added defects; that is a starting point, not a universal cutoff.

For each frame:

- **Matte found:** pixels at or above the threshold (after Grow) are
  reconstructed from the motion-compensated neighbouring frames. Every other
  pixel is **exactly** the source, bit for bit.
- **No matte file** (or a matte with no pixel above the threshold): the frame is
  the exact source. The diagnostic log (and the node, in hosts that show
  plugin messages) names the missing file. Check the folder and Frame offset.
- **Matte unreadable, malformed or of another size, or an interrupted export:**
  the render fails with a message. Nothing is ever guessed or resized.

What still applies with DART detection on: Input encoding, shot-change
detection (frames from another shot are never used for repair), Flash guard,
Blend repairs and Blend amount, the Mask input, painting, Spanish dirt removal
(repairs inside the paint *and* the matte), and every View. What does not:
Analyse, Remove dark/light spots, Sensitivity, Extra sensitivity, Analysis
detail, Limit spot size, Repair amount, Motion guard and the Guard/Skip
behaviour of Shot changes, because those choose *what* is repaired, which the
matte now decides. The effect's own analysis still guides its dirt-aware motion
refinement.

Not available with DART detection, and refused with a message: Auto recovery
(its model was trained on repairs chosen by the effect's own detection),
Additional source and Prepare shot. Reduced-resolution previews and Baselight
thumbnails show the uncleaned source; full-resolution renders are cleaned.

## Licences

- `tools/dart_masks.py`, the matte reader and the engine changes are part of
  Advanced Dirt Removal (MIT). No DART code or weights are copied into this
  repository or the plugin; the tool loads them from your own DART checkout at
  run time.
- DART's code and weights are MIT. Its weights bundle the RAFT-Sintel optical
  flow weights (BSD-3-Clause), and its code adapts SwinIR (Apache-2.0) and the
  recurrent design of RTN, whose repository states no licence. See DART's
  `LICENSE` and `THIRD_PARTY_LICENSES.md`; check them before using DART on
  commercial work.
- The mattes are your own data, derived from your frames.

## Tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
build/ofx/adr_dart_test cpu        # matte format; engine: replacement, orientation, order, API
ctest --test-dir build -R adr_dart
python3 tools/check_release.py build  # also runs the OFX contract (entry point) and adr_dart_test per backend
python3 -m unittest discover -s tests -p 'test_dart_masks.py' -v   # producer, no PyTorch needed
```

The tests use synthetic clips and mattes, and a stand-in for the DART network:

- `ofx/tests/dart_test.cpp`: the matte format (8/16-bit, header, malformed
  files, threshold, grow, geometry); and through the engine API a speck that
  native detection is set to ignore is repaired only where the matte marks it, a
  vertically mirrored speck is not (orientation), the source is exact outside
  the matte, and the frame is byte-identical whatever other frames' mattes,
  skipped frames or checkpoint resumes.
- `ofx/tests/contract_host.cpp` (OFX entry point): inside the matte the engine's
  repair, outside it the exact source; the same bytes after rendering other
  frames first and from a cold instance; a missing matte gives the source; an
  interrupted export, a mis-sized matte and Auto recovery are refused; DART off
  gives the native output exactly.
- `tests/test_dart_masks.py`: DART's windowing (every frame once, from the
  window DART uses), PGM bytes shared with the C++ test, 8-bit samples equal to
  DART's own saved masks, the pinned commit and weights checks, frame numbering,
  and the command line with the network replaced.

Not covered automatically: running the real DART network (it needs the
weights, PyTorch and preferably a GPU), the quality of DART's masks on real
film, and the Baselight per-frame window path inside an actual Baselight (it is
exercised through the engine, not through a Baselight host).

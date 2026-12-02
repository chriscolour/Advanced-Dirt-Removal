# Proposal: neural dirt detection and restoration with DART and WaveletMask

**Status:** Design proposal / experimental R&D, not an implementation.

## Objective

Extend Advanced Dirt Removal (ADR) with optional learned temporal dirt detection and restoration. Evaluate DART and WaveletMask independently, and expose both a restored RGB frame and a usable dust/defect matte. The primary target is professional colour and film-restoration workflows, where preserving legitimate picture information, grain, colour and dynamic range matters more than maximising apparent cleanliness.

The current ADR already performs motion-compensated single-frame dirt repair using neighbouring picture information, provides painting, mask input, auto recovery and difference views, and preserves untouched Cineon samples. These are the baseline to preserve and improve, not replace by default.

## Candidate models

### DART — first implementation candidate

- Repository: https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer
- Paper: https://arxiv.org/abs/2607.21219
- Weights: https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer/releases/tag/v1.0.0
- Model card: https://huggingface.co/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer

DART uses bidirectional recurrent processing, frozen RAFT motion estimation, a supervised soft defect-mask network and degradation-conditioned Swin restoration. Its public inference script already supports exporting restored images and masks (`--save-masks`). The upstream README reports approximately 6.6M parameters and a 52 MB checkpoint; seven-frame windows are the paper configuration.

First reproduce upstream inference on local test footage and inspect the mask tensor before any image quantisation. Verify mask semantics, temporal indexing, padding/cropping, per-channel versus single-channel outputs, and whether a mask-only execution path can omit unnecessary restoration computation. Do not assume a general degradation mask is a calibrated probability of dust. Assess whether the detector responds to grain, flicker, blur, scratches and genuine moving detail, and whether its colour-domain behaviour is acceptable on modern scans.

DART's full-frame restoration was trained using pixel, perceptual and adversarial losses. It may alter real detail, colour, sharpness or texture. Therefore expose its full RGB reconstruction as an explicitly selected experimental output, not the default repair mode.

The upstream README declares MIT licensing for code and DART weights, BSD-3-Clause for bundled RAFT code/weights and Apache-2.0 for adapted SwinIR blocks. Review the actual pinned license files, checkpoint provenance, training datasets and all runtime dependencies before commercial deployment or redistribution.

### WaveletMask — second candidate, especially for detection

- Repository: https://github.com/wscffaa/WaveletMask

WaveletMask introduces frequency-specific degradation detection to recurrent restoration. Its Haar DWT local high-frequency mask (LHFM) targets transient scratches and dust through temporal detail-band differences. Its global flicker mask (GFM) targets frame-level brightness changes. These cues are combined with RTN spatial indicators to gate temporal aggregation.

Investigate exposing the LHFM output independently as a local dust candidate matte, before combination with GFM or RTN. Compare raw local cue, combined gate and any calibrated dust mask. The full gate is not necessarily a dust-only matte; global flicker must not automatically be classified as dust. Test motion, fine hair, specular highlights and grain explicitly.

Upstream documents an Apache-2.0 source license, but as checked on 2026-12-02 its README still states that paper and pretrained weight links are pending. Its framework hydration, pinned BasicOFR revision and checkpoint-verification requirements must be followed. Do not claim a runnable pretrained backend before a compatible checkpoint is obtained and validated. Explore the available detector code separately, and consider training the local branch or full model using appropriately licensed clean/degraded image pairs if necessary. Any locally trained checkpoint must have its own documented license and data provenance.

## Proposed processing architecture

Keep detection and repair separable, even when a neural backend produces both in a single inference pass.

1. Obtain a shot-local temporal window in original source encoding and prepare a separate, reversible model-domain representation. Use identical, documented transforms across the window; no per-frame auto-normalisation that could create flicker.
2. Run selected detector: existing ADR, DART, or WaveletMask local detector when available. Return a raw defect score and, where supported, a candidate restored RGB image. Additional optional motion-confidence and occlusion data may be exposed.
3. Convert the detector score to a calibrated dust matte using user threshold, softness, size limits, dark/light restrictions and motion/shot/flash safeguards. Retain a separate raw mask for diagnostics.
4. Apply existing user paint/mask controls where supported. Respect protect/restore-original strokes. Keep Spanish/manual repair behaviour intact. A forced repair must still have a valid replacement; otherwise indicate failure rather than inventing a silent repair.
5. Select a reconstruction method independently from detection. Composite only within the effective repair matte in an appropriate documented working domain; copy original samples exactly outside it.
6. Return one requested OFX output/view per render call. Cache inference results so switching among views does not repeat expensive inference, subject to correct invalidation. Support image sequence matte export separately where the host permits.

### Output modes

| Output | Meaning |
| --- | --- |
| Restored (source-based) | Default proposed neural workflow: learned detection, existing ADR or upgraded motion-compensated temporal reconstruction from genuine neighbouring source pixels. |
| Restored (masked neural) | Use the selected model's reconstructed RGB as the repair candidate, constrained to the effective repair matte. Clearly distinguish this from original-pixel recovery. |
| Full neural restoration | Optional experimental model output for direct evaluation, with explicit warning that changes are not confined to dust; no claim of original detail or colour preservation. |
| Dust / defect matte | Effective repair matte after thresholds, motion/shot safeguards and user edits, normalised 0–1, white = repair, black = preserve. |
| Raw defect matte | Detector's unmodified score/cue, with documented interpretation and scaling. |
| Confidence / rejected regions | Optional diagnostics where available; separate from dust probability and the existing recovery matte. |
| Difference / red difference | Existing ADR diagnostic views, calculated against the actual final restored result. |

For an initial host-independent contract, the selected matte view should emit neutral grayscale RGB, with opaque alpha unless the host explicitly supports an alpha/matte mode. Investigate optional alpha-only output and float EXR matte sequence export without relying on multiple simultaneous OFX outputs. Preserve original input alpha for normal restored views and respect premultiplication. A zero effective matte must be a strict identity for the masked modes, including original encoded samples; do not run unaffected pixels through encode/decode or a lossy model conversion. Matte export must preserve frame numbers, dimensions, crop/data window and temporal correspondence, and be unaffected by display transforms.

### Motion estimation and source-based repair

DART already contains RAFT; initially evaluate it as released rather than swapping its trained flow module. Separately investigate using dense bidirectional flow to improve ADR's source-based repair if the current motion estimator is limiting:

- https://github.com/princeton-vl/SEA-RAFT — uncertainty-aware dense flow.
- https://github.com/msu-video-group/memfof — multi-frame flow.
- https://github.com/hzwer/Practical-RIFE — intermediate-frame reference, optional comparator rather than a replacement for explicit confidence-aware warping.

Compare warped previous and next source frames; require valid correspondence, forward/backward consistency, low occlusion risk, and agreement between neighbouring predictions before replacing a pixel. Use original high-bit-depth neighbouring samples, not the model's normalised RGB, in the source-based mode. Prefer conservative abstention if reliable samples are unavailable. Do not automatically classify all temporal differences as dirt. Multi-frame defects and persistent scratches remain outside the first milestone.

## Professional colour and host constraints

- Preserve existing classic ADR as the default, with identical saved-project behaviour and no new mandatory dependencies or checkpoint downloads. Existing byte-identical CPU/Metal/CUDA/OpenCL parity must remain intact for that path; neural cross-device equality is not assumed and must be tested separately.
- Handle 16/32-bit float where supported by OFX and the host. Validate negative values, super-whites, HDR values, Cineon and scene-linear working domains. Keep any model-domain clipping/tone mapping confined to the inference copy; never silently bake it into restored pixels.
- Start with native-resolution colour DPX/EXR test sequences at 2K and 4K. If model tiling, lower-resolution flow or inference scaling is required, quantify missed tiny specks, grain mismatch, borders and tile seams. Do not default to reducing the whole source image.
- Keep grain, texture and legitimate flashes/motion. Repaired regions may need local grain matching based on source neighbours; do not apply global denoising or sharpening. Clearly document if optional neural reconstruction invents local detail.
- Respect shot changes and source time bounds. Never infer across a cut; if a safe temporal window cannot be formed, abstain or use a documented one-sided mode. Check handles, first/last frame, retimes, proxy/render-scale changes, non-zero origins and OFX render windows.
- Design for random access, reverse playback, concurrent renders, partial requests and cancellation. Do not carry recurrent state across unrelated requests or shots. Use fixed shot-local windows and overlap strategy with deterministic frame mapping; test chunk boundaries and random-access equivalence.
- Cache by source identity/revision, shot/window, time, render scale, geometry, encoding, model/checkpoint hash, inference configuration and device as appropriate. Invalidate for input/model changes; keep cached raw inference distinct from adjustable matte and composite controls. Bound GPU memory and handle failures without returning silently corrupted frames.
- All inference should be local, with no uploads of production footage. Explicit model installation, offline operation after installation, integrity hashes, pinned versions, dependency licenses and no hidden network requests. Avoid loading untrusted pickle checkpoints.
- Initial prototype target: Linux NVIDIA CUDA, including an RTX A6000 48 GB; record peak VRAM, inference and total render time. Then evaluate Windows CUDA and macOS Apple Silicon, and other devices as supported. The existing native Metal/OpenCL/CPU paths must continue to work with neural features disabled. No claim of support before tests.
- Prototype with an isolated Python worker or standalone sequence tool outside the host, then evaluate a native runtime (e.g. ONNX Runtime if operators, recurrent/warp behaviour and output parity allow it). Do not impose Python/PyTorch or a particular runtime on all OFX installations before evaluation. If a backend is unavailable, surface a clear status and preserve classic ADR; no silent backend substitution.
- Test Baselight, Resolve and Nuke separately. Baselight integration is a target, not an existing verified capability. Keep AGENTS.md's local-build/no-CI rule; add no GitHub Actions workflows.

## Licensing and training provenance

Separate source-code, model-weight, runtime dependency and dataset rights. ADR's existing auto-recovery weights are CC BY-NC 4.0 even though its C++/OFX code is MIT. A new commercially usable path must not require those weights or silently activate them. Maintain a manifest for each candidate including upstream commit, checkpoint SHA-256, license files, dependencies, datasets and redistribution/use restrictions. Resolve any uncertainty before professional production deployment. Do not vendor models or checkpoints in the design PR.

Potential synthetic dust/mask training resource: https://github.com/TytanMikJas/AbsoluteDegradation. Review all texture, data and code rights. Prefer owned or explicitly licensed clean colour footage with synthetic transient dust and exact masks; split by source shot to avoid train/test leakage. Train detection-only variants if broader degradation masks are insufficient. Keep learned mask and source-based repair as separate components.

## Implementation milestones

1. **DART reference prototype:** pin upstream revision and checkpoint; run the upstream reference command `uv run python scripts/inference.py --input <clip> --output <dir> --save-masks --save-video` on non-confidential test footage. Inspect actual tensors and add a high-bit-depth sequence adapter, avoiding PNG/video quantisation in the production path. Produce original, raw mask, restored RGB, masked neural repair and difference outputs.
2. **WaveletMask evaluation:** pin revision, hydrate and verify framework, inspect LHFM/GFM/gate tensors, evaluate local detector separately if possible. Record checkpoint availability; evaluate full restoration only after a valid checkpoint is available. Do not block DART work on this dependency.
3. **Side-by-side benchmark:** classic ADR (with/without licensed auto recovery where permitted), DART, WaveletMask when available, and source-based repair driven by each matte. Compare native full restoration against matte-constrained reconstruction. Decide on precision/recall and performance targets after measuring baseline footage.
4. **OFX experimental integration:** define a detector/backend adapter, shared per-frame result contract, optional backend installation, cache, output views and conservative defaults. Reuse existing encoding, painting and diagnostic infrastructure. Keep unsupported model-specific controls hidden or disabled with an explanation.
5. **Production validation and release:** test all supported platforms/hosts, local build and release checks, licensing manifest, offline install, memory pressure and failure handling. Ship only after manual image QC and regression tests pass.

## Acceptance criteria / test plan

- At least DART prototype can return a reconstructed image and independently accessible defect matte for the same source frame. WaveletMask remains experimental until checkpoints and mask semantics are validated.
- Masked repair leaves all pixels outside the effective matte exactly unchanged in the original encoding; verify with numerical difference and identity tests on float and Cineon footage. A clean/no-defect clip must not be globally altered.
- Synthetic test set: small dark/light dust, fibres, varying opacity and size over moving textures; report mask precision, recall, false-positive area, object-level detection and repair error inside/outside known defects. Compare at matched recall rather than relying only on full-frame PSNR.
- Real test set: modern colour negative scans, grain, monochrome archival clips, high contrast, subtle dust, rapid camera motion, hair, sparks, snow/rain, moving speculars, genuine single-frame highlights, occlusions and scene cuts. Manual QC must include false removal of real details; record missed dust too.
- Check mask/repaired image alignment and polarity, export round-trip, grain and colour consistency, temporal flicker, no seams, and forward/reverse/random-access equivalence. Measure runtime and VRAM for 2K/4K, multiple temporal windows, tiles and cache reuse.
- Existing ADR tests remain unchanged and pass with the optional backend disabled. Model absence, invalid weight/license setup, incompatible runtime, insufficient memory and cancelled requests must not crash the host or alter saved projects silently.
- No model performance or production readiness claims until tests have actually been run and documented.

## Scope of this PR

Documentation and investigation plan only. No executable plugin changes, no bundled third-party models, no new dependencies, no release/version bump and no CI changes. Implementation can be split into subsequent PRs after the candidate comparison.

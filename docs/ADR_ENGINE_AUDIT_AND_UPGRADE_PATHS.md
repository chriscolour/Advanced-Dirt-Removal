# ADR 2.1.0 source audit and independent upgrade paths

**Status:** Technical investigation and design proposal; not an implementation or a measured benchmark.  
**Baseline:** [fabiocolor/Advanced-Dirt-Removal v2.1.0](https://github.com/fabiocolor/Advanced-Dirt-Removal/tree/v2.1.0).  
**Related proposal:** [PR #1: DART and WaveletMask neural dirt detection and restoration](https://github.com/chriscolour/Advanced-Dirt-Removal/pull/1). This document can be merged independently.

## Executive summary

The original ADR is a hybrid of classical motion-compensated temporal dirt removal and an optional learned false-positive recovery classifier. The primary cleaning algorithm is not neural or generative. Its motion estimator is a custom coarse-to-fine block matcher, its detector is based on temporal residuals and noise-adaptive rules, and its repair engine reconstructs pixels from real neighbouring frames. The optional ResNet-18 classifier attempts to reverse incorrect repairs, rather than discover missed dust or synthesize new RGB pixels.

The existing engine is therefore a useful foundation for professional finishing. Rather than replacing all of it with a general archival restoration network, investigate three independently selectable stages:

1. Modern neural optical flow to improve temporal correspondence.
2. Learned or wavelet-domain defect detection to improve dust mattes.
3. Existing high-bit-depth source-based reconstruction, with neural RGB reconstruction as a separate opt-in option.

The objective is better preservation of moving picture detail, a clean restored image, and a usable independent dust matte, with conservative defaults and a commercially usable path.

## 1. Current architecture

| Stage | Existing technology |
| --- | --- |
| Host integration | Native C++ OFX |
| Temporal input | Current frame plus two previous and two subsequent frames, where available |
| Motion estimation | Custom multilevel block matching; sum of absolute differences (SAD) with motion penalties |
| Defect detection | Motion-compensated temporal residual, temporal spread, noise analysis and spatial safeguards |
| Reconstruction | Float32 source-based reconstruction from up to four motion-aligned references |
| Post-processing | Repair and preservation masks, local contrast and edge blending |
| Optional auto recovery | Modified ResNet-18 binary classifier, operating on candidate repair regions |
| Hardware | Custom CUDA, Metal, OpenCL and CPU implementations |
| License | MIT engine/source; existing recovery checkpoint CC BY-NC 4.0 |

The engine uses the original shot's temporal context and the user guide notes that analysis can run sequentially from the first frame. It is not simply a stateless median filter. The existing pipeline and its cross-platform deterministic behavior are valuable regression baselines.

### 1.1 Motion estimation

Source:
- [engine/src/stages/motion.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/motion.cpp)
- [engine/src/kernels/motion_search.kern](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/kernels/motion_search.kern)
- [engine/src/kernels/motion.kern](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/kernels/motion.kern)

The pair estimator builds a four-to-seven-level pyramid. It searches coarse packed 8x8 blocks, upsamples candidate vectors between pyramid levels, estimates a global motion mode, regularizes vectors and retests selected blocks. A subsequent half-resolution luminance stage searches 16x16, 8x8 and, depending on pyramid size, 4x4 blocks. Gating and noise-adaptive thresholds restrict finer searches. Motion-vector arrays are represented as int16 vector pairs on block grids.

The search cost is SAD plus a displacement penalty, with texture-dependent scaling. It is substantially more elaborate than a fixed temporal median, but it is still classical block motion estimation, not RAFT, RIFE, GMFlow or a learned dense-flow model. Detection kernels implement a half-pixel four-tap compensation filter; inspect units and geometry at each interface before introducing an alternative flow field.

Possible limitations to test (not measured findings): mixed motion within blocks, small moving objects, occlusion boundaries, deforming objects, reflections, weak texture, grain, large displacements and genuine single-frame highlights. These are exactly the areas where poor alignment can create false dust candidates.

### 1.2 Detection and repair masks

Source:
- [engine/src/stages/detect.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/detect.cpp)
- [engine/src/kernels/detect.kern](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/kernels/detect.kern)
- [engine/src/stages/repair_frame.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/repair_frame.cpp)

The detector compensates the neighbouring analysis images to the current frame, combines aligned references, calculates a centered temporal residual and temporal spread, and estimates local noise from block statistics and histograms. Much of this analysis is in an 8-bit domain, distinct from the float repair domain. The kernels include weighted residuals, Gaussian filtering, confidence mapping, dilation and connected-component processing. Luma and RGB analysis modes are supported.

The repair stage builds a repair mask from residuals and noise and a separate preservation mask from conditioned temporal spread. Existing controls include light/dark dirt, sensitivity, analysis detail, spot size, motion guard, shot-change protection and flash protection. These controls should remain available to the extent their semantics are valid for new detectors.

Important: the repair mask, preservation mask, recovery matte and actual final repair contribution are different signals and can have different internal polarities. Establish their exact semantics at the integration boundary rather than assuming any existing byte mask is an export-ready white=dust matte.

### 1.3 Float reconstruction

Source:
- [engine/src/kernels/repair.kern](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/kernels/repair.kern)
- [engine/src/stages/repair.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/repair.cpp)
- [engine/src/stages/repair_frame.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/repair_frame.cpp)

The reconstruction works on float32 features, not the quantized analysis images. One reference yields its value, two references yield their average; with three or four references the kernel forms pairwise averages and ranks them by a cost combining reference disagreement and departure from the current sample. It then combines selected candidates using weighted averages. This is a robust pairwise reconstruction heuristic, not a simple temporal median, neural inpainting or exact copying of a single neighbouring pixel in all cases.

The repair and preservation masks govern how much original information is retained. The finish stages blend repair edges and convert features back to RGB. For Cineon the documented workflow converts to linear for cleaning and applies only the encoded change to the original log samples. Untouched log pixels remain unchanged. See [user guide](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/docs/USER_GUIDE.md).

Keep this reconstruction path available even when learned motion or detection is enabled. It is non-generative, though warping and weighted interpolation can still introduce artifacts or mismatched grain.

### 1.4 Optional ResNet-18 auto recovery

Source:
- [tools/convert_recovery_model.py](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/tools/convert_recovery_model.py)
- [engine/src/stages/nn_recovery.cpp](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/stages/nn_recovery.cpp)
- [engine/src/kernels/nn.kern](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/engine/src/kernels/nn.kern)
- [ofx/resources/recovery-model.json](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/ofx/resources/recovery-model.json)

The converter identifies the architecture as a timm ResNet-18 modified for 13 input channels and one output logit. Each candidate repair is classified using a 160x160 crop:

| Input | Channels |
| --- | ---: |
| Previous source frame | 3 |
| Current original frame | 3 |
| Cleaned current frame | 3 |
| Next source frame | 3 |
| Candidate spot mask | 1 |
| Total | 13 |

The table describes semantic inputs, not tensor channel ordering; confirm exact order in the implementation.

The implementation converts source/cleaned RGB into 10-bit codes (Cineon where appropriate), enlarges frames narrower than 3000 pixels by 2x with bicubic interpolation, finds 8-connected changed regions where maximum channel difference exceeds eight 10-bit codes and scores components of at least three pixels. Crops are converted to byte inputs by shifting the codes down two bits. A single sigmoid probability per component is rasterized back into a recovery probability map at native resolution. The host thresholds that map to return original picture information.

Convolution batch normalization is folded into the weights during conversion. Stored convolution weights use FP16, biases FP32; the native runtime converts weights to FP32 and performs FP32 inference using its own kernels. PyTorch is used in checkpoint conversion, not required as the native inference runtime.

This classifier is a **false-positive recovery stage**. It does not estimate motion, generate RGB, or independently detect dirt missed by the classical detector. Its recovery matte expresses likelihood that a candidate repair removed real picture detail, not likelihood that a pixel contains dirt.

The checkpoint is CC BY-NC 4.0 ([WEIGHTS_LICENSE](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/WEIGHTS_LICENSE)); the code is [MIT](https://github.com/fabiocolor/Advanced-Dirt-Removal/blob/v2.1.0/LICENSE). The exact training corpus and any ImageNet initialization have not been established by this audit. Do not infer training provenance or commercial permission from the architecture name. Obtain author clarification or use independently cleared alternatives before relying on the checkpoint for paid productions.

## 2. Independent upgrades

### A. Replace or augment block motion estimation with modern optical flow

Candidates:
- [MEMFOF](https://github.com/msu-video-group/memfof): multi-frame dense optical flow, particularly interesting for forward/backward temporal correspondence.
- [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT): learned dense flow with uncertainty-related predictions; validate uncertainty calibration on film material.
- [RAFT](https://github.com/princeton-vl/RAFT): reference neural flow baseline and the flow model used inside DART.
- [Practical-RIFE](https://github.com/hzwer/Practical-RIFE): frame interpolation comparator, not the preferred source-pixel warping backend.

Treat these as candidates, not established quality improvements. Flow direction, coordinate conventions, subpixel precision, padding, resizing, occlusion confidence and invalid samples must be standardized. Keep vector/confidence data separate from RGB; the network should estimate correspondence only in the source-based path.

Implement a shot-local flow adapter returning current-to-reference displacement and validity/confidence, initially in a standalone reference prototype. Do not merely downsample dense flow onto existing block grids without measuring loss of fine-motion information. Investigate adapting the warping interface for dense per-pixel flow while retaining the native float repair and masks. Compare dense warping with the original block matcher and use forward/backward consistency, neighbour agreement, cut checks and conservative abstention in uncertain areas.

### B. Improve dust detection independently of RGB restoration

- [DART](https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer): investigate supervised soft MaskNet outputs, independent of full-frame restoration where feasible. DART itself uses frozen RAFT; first benchmark as released rather than swapping the embedded flow module blindly.
- [WaveletMask](https://github.com/wscffaa/WaveletMask): investigate the local high-frequency mask module (LHFM) before fusion with the global flicker and RTN gates. Haar detail bands and temporal differences are promising for transient dirt, but grain and moving fine edges also contain high frequencies. A general degradation gate is not automatically a calibrated dust probability.

DART's upstream README documents MIT code and weights and third-party terms; WaveletMask documents Apache-2.0 code but its pretrained weight availability was pending when checked on 2026-12-02. Verify current checkpoints and rights, including dependencies and training assets, before integrating. Do not block DART or classical motion experiments on WaveletMask's full-model weights.

Compare the original detector, learned score alone and hybrid detector. A hybrid can combine temporal residual, local wavelet cue, neighbour agreement and motion validity, but do not blindly union all masks; calibrate precision versus recall. Preserve separate raw defect score, refined/effective repair matte, and uncertainty/rejection diagnostics. Integrate existing painting and protection controls without silently turning a protection matte into a repair matte.

### C. Keep reconstruction independent of the detector

Proposed modes:
- **Source-based repair:** original ADR float reconstruction (or a dense-flow adaptation) from genuine neighbouring samples. Default experimental combination.
- **Masked neural restoration:** DART or WaveletMask RGB candidate, composited only within the effective dust matte. Clearly label possible invented detail.
- **Full neural restoration:** opt-in comparison mode, potentially changing grain, color and texture throughout the frame. Not the default in professional dust-only finishing.

For a masked repair, copy original encoded samples exactly wherever effective matte is zero. Model input normalization, quantization or clipping must not affect untouched source samples. Use a documented domain for blend and preserve alpha. Ensure the user can select a white=repair, black=preserve defect matte independently of RGB, with the actual effective repair contribution distinguished from raw detection or legacy recovery probability. Investigate float EXR matte export and host-specific alpha output; do not assume OFX supports simultaneous independent image outputs in every host.

## 3. Suggested experimental matrix

Run the same shot and settings through each configuration, with identical input transforms and a record of checkpoint, backend, precision and parameters.

| Experiment | Motion | Detection | Reconstruction |
| --- | --- | --- | --- |
| Baseline 1 | ADR | ADR | ADR |
| Baseline 2 (only where licensed) | ADR | ADR + legacy auto recovery | ADR |
| A1 | MEMFOF | ADR-adapted | ADR-adapted |
| A2 | SEA-RAFT | ADR-adapted | ADR-adapted |
| B1 | ADR | DART mask | ADR |
| B2 | ADR | WaveletMask LHFM | ADR |
| AB1 | Best validated learned flow | DART or hybrid mask | ADR-adapted |
| AB2 | Best validated learned flow | WaveletMask or hybrid mask | ADR-adapted |
| C1 | Model-native | Model-native | Masked neural candidate |
| C2 | Model-native | Model-native | Full neural candidate |

The independent motion column describes the reconstruction/ADR flow adapter. DART and WaveletMask may still use internal alignment for their own detection. Replacing those internal modules is a separate experiment requiring validation and potentially retraining. Do not infer that B1 or B2 actually removes their internal motion estimation.

Prefer improving the recall of true dirt while maintaining or increasing precision at matched operating points. For professional use, falsely removing legitimate details is often more objectionable than leaving a few missed specks.

## 4. Implementation and verification plan

1. Preserve the original v2.1.0 engine as a stable baseline; capture timing, peak VRAM, actual repair mask, preservation mask, difference image and optional licensed recovery matte. Add no mandatory model dependencies.
2. Build an offline flow comparison tool using native 2K/4K source, deterministic shot-local windows and original high-bit-depth sampling. Evaluate MEMFOF/SEA-RAFT against ADR with the same detector and reconstruction where mathematically comparable.
3. Build independent DART and WaveletMask mask adapters (WaveletMask full inference contingent on checkpoint availability). Return raw scores, refined masks and optional RGB candidates. Test learned masks before coupling to restoration.
4. Run the matrix, measuring mask precision/recall, false-positive area, missed specks, object-level precision, repair error, temporal flicker, performance and VRAM. Evaluate precision at matched recall; do not use only full-frame PSNR.
5. Port the best validated combinations to an optional OFX backend. Preserve existing project compatibility, existing painting and classic mode, device handling and local build/no-CI policy. Initial target Linux NVIDIA CUDA; evaluate Baselight, Resolve and Nuke independently, then other supported systems. Do not advertise untested host support.

Test material must include licensed or owned colour negative scans, monochrome archival footage, synthetic defects with exact ground truth, dark and light dust, fine hair, grain, sparks, rain, snow, moving speculars, rapid camera motion, occlusion, scene cuts, flashes, high contrast and HDR/negative or above-one values. Test scene boundaries, random access, concurrent renders, proxy scaling, native resolution, tile seams and temporal chunk boundaries. Preserve original samples outside the effective matte in the masked modes. Test model absence, memory pressure and safe fallback. Existing deterministic backend parity must remain intact for classic mode.

Maintain a model and data provenance manifest with checkpoint hashes, pinned revisions, code/weights/dependency licenses and training-data evidence. A professional commercial workflow must not require or silently invoke the existing NC recovery weights. A possible future replacement is a separately trained false-positive classifier or learned dust detector with explicitly cleared rights. Permissive architecture/code licenses alone are insufficient to establish checkpoint and dataset suitability.

## Scope and unresolved questions

This document records a source audit and a proposed architecture. It does not claim measured quality improvements, verified model performance, commercial clearance of every candidate, exact training provenance of the existing classifier, or a working neural OFX backend. No executable code, checkpoint, build configuration or release workflow is changed. See PR #1 for the complementary DART/WaveletMask output and integration specification.

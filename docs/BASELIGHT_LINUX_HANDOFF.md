# Handoff: build Advanced Dirt Removal for Baselight on Linux

**From:** Claude Code session on a macOS Baselight 7.0.4 workstation (Apple M1 Ultra), 2026-12-02.
**To:** the agent that builds and tests the Linux Baselight version.
**Branch to start from:** `agent/baselight-compat` (draft PR #3). This handoff branch adds only this file.

## Read first

1. Storyline policy and runbooks. Search `RUNBOOK_INDEX.md` for `advanced-dirt-removal`. Runbook `baselight-ofx-advanced-dirt-removal.md` is in `Storyline-Studios/agents-md` PR #79 until merged: read it from that branch if it is not on the share yet.
2. FilmLight `filmlight-docs/OFX_in_Baselight.txt` on the support share, all sections. The Linux work depends on *Architecture*, *Sequential rendering*, *GPU resource arbitration* and *Image orientation*.
3. This repository: `docs/BUILD.md`, `installers/linux/`, `AGENTS.md` (no GitHub Actions; build locally).
4. PR #3 in this fork for what changed and why.

## Where it stands

| | macOS Baselight 7.0.4 (M1 Ultra, Metal) | Linux Baselight |
| --- | --- | --- |
| Output geometry fix (`b4d1500`) | Verified | Untested |
| Frame-independent windowed cleaning (`323889f`) | Verified: renders, scrubbing stable, good result | Untested |
| Thumbnail pass-through (`8648dfa`) | Built, not yet confirmed | Untested |
| VRAM arbitration | **Not implemented** | Required |
| CUDA device selection from Baselight | Not applicable (Metal) | **Not implemented** |

The three Baselight changes are host-independent C++ in `ofx/src/adr_ofx.cpp` and `ofx/src/preview_render.h`. They switch on when the OFX host name or label contains `Baselight` or `FilmLight` (`frameIndependentHost()`), or with `ADR_FRAME_INDEPENDENT=1`.

## Target hosts

This repository is public. Host names, addresses and roles are in the private `storyline-machine-inventory.md` (agents-md); read them there and recheck live.

What matters for the build, as of 2026-11:

- OS: Rocky Linux 8.8 (glibc 2.28).
- NVIDIA driver 570 (CUDA 12.8 at most).
- Render GPUs: Quadro RTX 6000 (Turing, CC 7.5) on the test seat; RTX A6000 (Ampere, CC 8.6) on production seats.
- UI GPU: Quadro P1000 (Pascal, CC 6.1).
- Use the test seat first.

Check the selected build live with `readlink -f /usr/fl/.current`, and the GPUs with `nvidia-smi`. Ask before any change on any Baselight, and never touch production seats without explicit approval.

## Work to do

### 1. Build (no Baselight host involved)

- Upstream builds the Linux release with `sh installers/linux/build_portable.sh <version>` in a `manylinux_2_28` Docker container. The result loads on glibc 2.28, so it suits Rocky 8.8.
- **CUDA version risk:** that script installs **CUDA 13** nvcc wheels. Driver 570 supports CUDA up to 12.8. A CUDA 13 build will likely fail to start CUDA on these hosts and fall back to OpenCL or CPU (the plugin logs the backend it picked: `GPU: cuda|opencl|cpu / <device>`). Either:
  - build with CUDA 12.x wheels (`nvidia-cuda-nvcc-cu12` and the matching runtime/crt; adjust `CUDA_PATH`), or
  - get an approved driver upgrade to 580 or later (`nvidia-driver.md`; this is a high-risk change on production seats).

  Confirm which, and check how `engine/cmake/cuda_kernels.cmake` picks architectures. Include sm_75 (RTX 6000) and sm_86 (A6000).
- The P1000 (Pascal, CC 6.1) cannot run ADR's CUDA kernels (CC 7.5 or newer needed). Never let ADR pick it (see step 3).
- Do not install compilers, Docker or packages on a Baselight. Ask the user where to build (a non-Baselight Linux box with Docker). Keep the build output off local Baselight disks except for the installed bundle.

### 2. VRAM arbitration (required on Linux)

The Baselight renderer can take all VRAM. A plugin gets 256 MB unless it asks for more. ADR peaked at ~1.7 GB on a 4K shot. Implement as in `OFX_in_Baselight.txt`:

- Set `uk.ltd.filmlight.GetVRAMRequirementsSupported` (int 1) on the effect descriptor, and answer the action `uk.ltd.filmlight.GetVRAMRequirements` with `uk.ltd.filmlight.VRAMRequired` [0] = needed bytes, [1] = wanted bytes. Derive these from frame size, the window (12 frames) and the engine's buffers. Measure; the log prints `GPU memory peak` per sequence.
- Handle `uk.ltd.filmlight.ActionSetAllocatedVRAM`: free GPU resources down to `uk.ltd.filmlight.AllocatedVRAM` immediately.
- Respect `uk.ltd.filmlight.AllocatedVRAM` passed in the render in-args.

### 3. Use only Baselight's assigned GPU

Render in-args carry `uk.ltd.filmlight.CUDADevice` (int), `…MetalDevice`, `…CLPlatform` and `…CLDevice`. Baselight runs one render process per GPU. ADR currently picks its own device (Metal → CUDA → OpenCL → CPU, `ADR_BACKEND` override). In Baselight it must create its CUDA or OpenCL context on the given device only. Check `HostGpuScope` / `adr_host::gpuTransportActive()` (`ADR_HOST_GPU_TRANSPORT`) and the engine context creation.

### 4. Things to check on Linux that macOS did not exercise

- **Image orientation:** Baselight CPU images have negative `kOfxImagePropRowBytes`; GPU textures are flipped bottom-up. `Image::row()` handles negative stride, but the GPU transport requires `stride>0` (`require(stride>0, "GPU host transport requires positive rowBytes")`). Verify which path Baselight Linux uses.
- **Geometry:** on macOS the source had an expanded working format (`51,-32,3744,2217` vs output `51,0,3744,2160`). Expect the same; the log line `output geometry differs` shows it.
- **Thumbnails:** Baselight 7 renders them on the main render GPU. Confirm the pass-through (`preview frame N shown uncleaned (thumbnail)`).
- **Plugin log location on Linux:** `~/.local/state/fabiocolor/advanced-dirt-removal/logs` for the user the render process runs as.
- `invalid source frame range` from `IsIdentity`/`GetFramesNeeded` appeared in the macOS UI process. It was harmless there; note whether it appears on Linux.

### 5. Install and test on the test seat (after approval)

- Install location: `/usr/OFX/Plugins/AdvancedDirtRemoval.ofx.bundle`, on the node (`OFX_in_Baselight.txt`, Architecture). Upstream `installers/linux/install.sh` does this with sudo. Read it first.
- Back up any existing bundle outside `/usr/OFX/Plugins` before replacing it. Close Baselight first, and check for active renders.
- Test on a test scene, never a client scene:
  - picture in the viewer;
  - scrub back and forth;
  - Shots view thumbnails;
  - a short render to WIP (never local disk or `/tmp`);
  - `nvidia-smi` while rendering (stays within the allocation, uses the render GPU, not the P1000).
- Keep Auto recovery off: CC BY-NC 4.0 weights, and it reads the whole shot.
- Rollback: remove the bundle and restore the backup.

## Deliverables

- Commits on a new `agent/…` branch off `agent/baselight-compat`, and a draft PR in `chriscolour/Advanced-Dirt-Removal`. No merge without the user's go-ahead. No GitHub Actions.
- Update `baselight-ofx-advanced-dirt-removal.md` in agents-md through a PR: Linux build, install, results, and failure modes found.
- Report to the user: backend and device used, VRAM numbers, timings per 4K frame, and anything left open.

## Build notes from macOS (for comparison)

- CMake 4 does not set the macOS SDK (`-DCMAKE_OSX_SYSROOT`). Not relevant on Linux, but CMake 4 is what `pip install cmake` gives now.
- The project's checks: `ctest` in the build dir, then the OFX contract test (`tools/check_release.py build --backends cuda,opencl,cpu` on Linux). With `ADR_FRAME_INDEPENDENT=1` forced, the contract check `concurrent frames query preserves temporal range` fails by design.

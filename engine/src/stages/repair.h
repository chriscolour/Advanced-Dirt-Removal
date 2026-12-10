// Group "repair": float repair, reconstruction, RGB conversion and the
// float post-repair contrast limiter.
#pragma once

#include <map>

#include "controls.h"
#include "stages/detect.h"
#include "stages/stages.h"

namespace adr {

// compensate_float_plane with unbounded limits (+-FLT_MAX), one channel of a
// (3,H,W) float32 tensor -> (H,W) float32.
Tensor compensate_float(Device& device, const Tensor& features, int channel, const Tensor& vectors);

struct FloatRepair {
  Tensor output;             // (3,H,W) float32 repaired features
  Tensor repair_mask;        // (H,W) uint8
  Tensor preservation_mask;  // (H,W) uint8
};

// External detection (for example a DART matte): the repair decision for one
// frame, in the engine's bottom-up analysis orientation. repair: (H,W) uint8,
// nonzero = reconstruct the pixel from the motion-compensated references.
// preserve: (H,W) uint8 blend weight of the original (255 keeps it, 0 takes
// the reconstruction), as the native preservation mask.
struct RepairMaskOverride {
  Tensor repair, preserve;
};

// repair_float_frame. reference_features/refined follow reference_offsets.
// With override_masks the native repair and preservation masks are not built;
// motion compensation and reconstruction are unchanged.
FloatRepair repair_float_frame(Device& device, const Tensor& current_features,
                               const std::vector<Tensor>& reference_features, const std::vector<Tensor>& refined,
                               const std::vector<int>& reference_offsets, const FrameDetection& detection,
                               const Prepared& current, const std::vector<const Prepared*>& references,
                               const Controls& controls, const RepairMaskOverride* override_masks = nullptr);

// float_features_to_rgb + limit_float_repair_contrast per channel (when
// blend_repairs) and the final vertical flip. original: top-down source
// RGB (H,W,3) float32. Writes top-down (H,W,3) float32 into output.
void finish_rgb(Device& device, const Tensor& repaired_features, const Buffer& original, int h, int w,
                const Controls& controls, const Buffer& output);

}  // namespace adr

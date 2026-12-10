// DART detection: the matte file contract (ofx/src/dart_matte.h) and the
// engine's external-detection API (adr_sequence_set_detection) on synthetic
// clips. Usage: adr_dart_test [backend] (default cpu).
#include "../src/dart_matte.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "adr/adr.h"

namespace {

void check(bool value, const std::string& name) {
  if (!value) throw std::runtime_error("FAIL: " + name);
}
void rejects(const std::function<void()>& action, const std::string& name, const char* contains = nullptr) {
  try {
    action();
  } catch (const std::exception& e) {
    check(!contains || std::string(e.what()).find(contains) != std::string::npos,
          name + " (message: " + e.what() + ")");
    return;
  }
  check(false, name + " must be rejected");
}
std::string bytes(std::initializer_list<int> list) {
  std::string s;
  for (int v : list) s.push_back(char(v));
  return s;
}

// The golden file shared with tests/test_dart_masks.py: a 3x2 8-bit matte,
// top row 0 128 255, bottom row 127 1 0, as written by tools/dart_masks.py.
const std::string kGolden8 = std::string("P5\n3 2\n255\n") + bytes({0, 128, 255, 127, 1, 0});
// The same probabilities at 16 bits (most significant byte first).
const std::string kGolden16 =
    std::string("P5\n3 2\n65535\n") + bytes({0, 0, 0x80, 0x00, 0xff, 0xff, 0x7f, 0xff, 0x00, 0x01, 0, 0});

void matteFormat() {
  auto m = dart_matte::parsePgm(kGolden8);
  check(m.width == 3 && m.height == 2 && m.maxval == 255, "8-bit header");
  check(m.values == std::vector<uint16_t>({0, 128, 255, 127, 1, 0}), "8-bit samples, top row first");
  auto m16 = dart_matte::parsePgm(kGolden16);
  check(m16.maxval == 65535 && m16.values == std::vector<uint16_t>({0, 0x8000, 0xffff, 0x7fff, 1, 0}),
        "16-bit samples are big-endian");
  auto commented = dart_matte::parsePgm(std::string("P5 # DART\n# more\n3\t2\r\n255\n") + bytes({0, 128, 255, 127, 1, 0}));
  check(commented.values == m.values, "comments and any whitespace in the header");

  rejects([] { dart_matte::parsePgm("P2\n3 2\n255\n0 0 0 0 0 0"); }, "ASCII PGM", "P5");
  rejects([] { dart_matte::parsePgm("P5\n3 2\n"); }, "truncated header", "truncated");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n255\n") + bytes({0, 1, 2, 3, 4})); }, "short data", "size");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n255\n") + bytes({0, 1, 2, 3, 4, 5, 6})); }, "long data", "size");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n0\n") + bytes({0, 0, 0, 0, 0, 0})); }, "maxval 0", "maxval");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n70000\n") + std::string(12, '\0')); }, "maxval > 65535", "maxval");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n100\n") + bytes({0, 0, 101, 0, 0, 0})); }, "sample > maxval", "maxval");
  rejects([] { dart_matte::parsePgm(std::string("P5\n0 2\n255\n")); }, "zero width", "dimensions");
  rejects([] { dart_matte::parsePgm(std::string("P5\n3 2\n255") + bytes({0, 128, 255, 127, 1, 0})); }, "missing header terminator");

  // Threshold: s / maxval >= threshold, never a zero sample.
  check(dart_matte::binarize(m, .5, 0) == std::vector<uint8_t>({0, 255, 255, 0, 0, 0}), "8-bit threshold 0.5: 128 in, 127 out");
  check(dart_matte::binarize(m16, .5, 0) == std::vector<uint8_t>({0, 255, 255, 0, 0, 0}), "16-bit threshold 0.5");
  check(dart_matte::binarize(m, .001, 0) == std::vector<uint8_t>({0, 255, 255, 255, 255, 0}), "zero is never damage");
  rejects([&] { dart_matte::binarize(m, 0, 0); }, "threshold 0");
  rejects([&] { dart_matte::binarize(m, .5, -1); }, "negative grow");

  // Grow: square dilation, clipped at the frame edge.
  dart_matte::Matte dot;
  dot.width = 7;
  dot.height = 5;
  dot.maxval = 255;
  dot.values.assign(35, 0);
  dot.values[2 * 7 + 3] = 255;  // centre (3,2)
  dot.values[0] = 255;          // corner (0,0)
  for (int grow : {0, 1, 2}) {
    const auto on = dart_matte::binarize(dot, .5, grow);
    for (int y = 0; y < 5; ++y)
      for (int x = 0; x < 7; ++x) {
        const bool expected = (std::abs(x - 3) <= grow && std::abs(y - 2) <= grow) || (x <= grow && y <= grow);
        check((on[size_t(y) * 7 + x] != 0) == expected,
              "grow " + std::to_string(grow) + " at " + std::to_string(x) + "," + std::to_string(y));
      }
  }

  // Files: frame-<N>.pgm, missing is not an error, geometry must match exactly.
  check(dart_matte::fileName(86400) == "frame-86400.pgm" && dart_matte::fileName(-3) == "frame--3.pgm", "file names");
  const auto folder = std::filesystem::temp_directory_path() / ("adr-dart-test-" + std::to_string(std::random_device{}()));
  check(std::filesystem::create_directory(folder), "unique test directory");
  { std::ofstream(folder / "frame-7.pgm", std::ios::binary) << kGolden8; }
  dart_matte::Matte loaded;
  check(!dart_matte::load(dart_matte::file(folder.u8string(), 8), 3, 2, loaded), "missing matte reports false");
  check(dart_matte::load(dart_matte::file(folder.u8string(), 7), 3, 2, loaded) && loaded.values == m.values, "matte loads");
  rejects([&] { dart_matte::load(dart_matte::file(folder.u8string(), 7), 4, 2, loaded); }, "other geometry", "never scaled");
  { std::ofstream(folder / "frame-9.pgm", std::ios::binary) << "P5\n3 2\n255\n"; }
  rejects([&] { dart_matte::load(dart_matte::file(folder.u8string(), 9), 3, 2, loaded); }, "malformed file", "frame-9.pgm");
  std::filesystem::remove_all(folder);

  // Outside the matte the output is the source, bit for bit.
  std::vector<float> src{.1f, .2f, .3f, .4f, .5f, .6f}, cleaned{9, 9, 9, 8, 8, 8}, out;
  dart_matte::keepSourceOutside(src, cleaned.data(), {0, 255}, out);
  check(out == std::vector<float>({.1f, .2f, .3f, 8, 8, 8}), "composite keeps the exact source outside the matte");
  std::cout << "matte format: parse, reject, threshold, grow, files, geometry and composite passed\n";
}

// ---- Engine: a dark speck the native detector is told to ignore. ----
constexpr int W = 256, H = 256, N = 7, SPECK_FRAME = 3;
// Speck A at the top-left, speck B its exact vertical mirror at the bottom-left:
// a matte applied upside down would repair B instead of A.
constexpr int AX = 40, AY = 40, SIZE = 6, BY = H - AY - SIZE;

float background(int x, int y, int frame) {
  uint32_t s = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(frame) * 83492791u;
  s ^= s >> 13;
  s *= 0x5bd1e995u;
  s ^= s >> 15;
  const float grain = (float(s & 0xffff) / 65535.f - .5f) * .01f;
  return .35f + .15f * std::sin(x * .07f) * std::cos(y * .05f) + grain;
}
bool inBox(int x, int y, int bx, int by, int margin = 0) {
  return x >= bx - margin && x < bx + SIZE + margin && y >= by - margin && y < by + SIZE + margin;
}
std::vector<float> clip() {
  std::vector<float> rgb(size_t(N) * W * H * 3);
  for (int f = 0; f < N; ++f)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        float v = background(x, y, f);
        if (f == SPECK_FRAME && (inBox(x, y, AX, AY) || inBox(x, y, AX, BY))) v = .02f;
        for (int c = 0; c < 3; ++c) rgb[((size_t(f) * H + y) * W + x) * 3 + c] = v * (1.f + .1f * c);
      }
  return rgb;
}
std::vector<uint8_t> boxMatte(int bx, int by, int margin) {
  std::vector<uint8_t> m(size_t(W) * H, 0);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (inBox(x, y, bx, by, margin)) m[size_t(y) * W + x] = 255;
  return m;
}

struct Engine {
  adr_context* context = nullptr;
  explicit Engine(const char* backend) {
    char error[2048] = {};
    context = adr_context_create(backend, error, sizeof error);
    check(context != nullptr, std::string("engine context: ") + error);
  }
  ~Engine() { adr_context_destroy(context); }
};
using Sequence = std::unique_ptr<adr_sequence, void (*)(adr_sequence*)>;

adr_controls ignoreDarkAndLight() {
  adr_controls c;
  adr_controls_default(&c);
  c.remove_dark = 0;  // native detection repairs neither dark nor light spots
  c.remove_light = 0;
  return c;
}

// Renders `target`; mattes[frame] (if any) is set just before each frame is reached.
// skipOthers: frames before the target are skipped instead of rendered.
std::vector<float> render(Engine& engine, const std::vector<float>& rgb, int target,
                          const std::vector<std::pair<int, std::vector<uint8_t>>>& mattes, bool skipOthers,
                          adr_history* history = nullptr) {
  const adr_controls c = ignoreDarkAndLight();
  char error[2048] = {};
  Sequence seq(history ? adr_sequence_create_resumable(engine.context, &c, W, H, N, history, target, error, sizeof error)
                       : adr_sequence_create(engine.context, &c, W, H, N, error, sizeof error),
               adr_sequence_destroy);
  check(bool(seq), std::string("sequence: ") + error);
  for (auto& m : mattes)
    if (m.first >= adr_sequence_next_output(seq.get()))
      check(adr_sequence_set_detection(seq.get(), m.first, m.second.data(), W, error, sizeof error) == 0,
            std::string("set detection: ") + error);
  std::vector<float> out(size_t(W) * H * 3), result;
  for (;;) {
    const int next = adr_sequence_next_output(seq.get());
    check(next >= 0, "target reached");
    const int f = next < target && skipOthers ? adr_sequence_skip(seq.get(), error, sizeof error)
                                               : adr_sequence_pull(seq.get(), out.data(), size_t(W) * 12, error, sizeof error);
    check(f >= -1, std::string("render: ") + error);
    if (f == target) return out;
    if (f >= 0) continue;
    const int source = adr_sequence_next_source(seq.get());
    check(source >= 0, "source pending");
    check(adr_sequence_push(seq.get(), rgb.data() + size_t(source) * W * H * 3, size_t(W) * 12, error, sizeof error) == 0,
          std::string("push: ") + error);
  }
}

// Mean absolute difference from the clean background inside a box (green channel).
double boxError(const std::vector<float>& out, int bx, int by) {
  double sum = 0;
  for (int y = by; y < by + SIZE; ++y)
    for (int x = bx; x < bx + SIZE; ++x) sum += std::fabs(out[(size_t(y) * W + x) * 3 + 1] - background(x, y, SPECK_FRAME) * 1.1);
  return sum / (SIZE * SIZE);
}

void engineDetection(const char* backend) {
  Engine engine(backend);
  const auto rgb = clip();
  const std::vector<float> source(rgb.begin() + size_t(SPECK_FRAME) * W * H * 3, rgb.begin() + size_t(SPECK_FRAME + 1) * W * H * 3);

  // Premise: with dark and light spots off, native detection leaves both specks.
  const auto native = render(engine, rgb, SPECK_FRAME, {}, false);
  check(boxError(native, AX, AY) > .2 && boxError(native, AX, BY) > .2, "native detection ignores both specks");

  // The matte over A replaces detection: A is filled from the neighbouring
  // frames, B (not in the matte) stays, so the matte is applied top-down.
  const auto matteA = boxMatte(AX, AY, 2);
  const auto dart = render(engine, rgb, SPECK_FRAME, {{SPECK_FRAME, matteA}}, false);
  check(boxError(dart, AX, AY) < boxError(native, AX, AY) * .35, "speck A repaired from neighbouring frames (error " + std::to_string(boxError(dart, AX, AY)) + ")");
  check(boxError(dart, AX, BY) > .2, "speck B outside the matte is not repaired");
  std::vector<float> composite;
  dart_matte::keepSourceOutside(source, dart.data(), matteA, composite);
  for (size_t k = 0; k < matteA.size(); ++k)
    if (!matteA[k])
      for (int c = 0; c < 3; ++c) check(composite[k * 3 + c] == source[k * 3 + c], "exact source outside the matte");

  // Only the rendered frame's matte matters: other frames' mattes, skipped
  // frames and resuming from a motion-history checkpoint give the same bytes.
  auto busy = boxMatte(100, 100, 20);
  const auto withOthers = render(engine, rgb, SPECK_FRAME, {{1, busy}, {2, busy}, {SPECK_FRAME, matteA}, {4, busy}}, false);
  check(withOthers == dart, "other frames' mattes do not change this frame");
  const auto skipped = render(engine, rgb, SPECK_FRAME, {{SPECK_FRAME, matteA}}, true);
  check(skipped == dart, "skipping earlier frames gives the same frame");
  {
    adr_history* history = adr_history_create();
    render(engine, rgb, N - 1, {{1, busy}, {5, busy}}, false, history);  // records checkpoints with other mattes
    check(adr_history_resume_frame(history, SPECK_FRAME) > 0, "a checkpoint exists before the target");
    const auto resumed = render(engine, rgb, SPECK_FRAME, {{SPECK_FRAME, matteA}}, false, history);
    adr_history_destroy(history);
    check(resumed == dart, "resuming from a checkpoint gives the same frame");
  }
  const auto again = render(engine, rgb, SPECK_FRAME, {{SPECK_FRAME, matteA}}, false);
  check(again == dart, "repeatable");

  // API contract: a cleared matte restores native detection; bad calls are refused.
  {
    const adr_controls c = ignoreDarkAndLight();
    char error[2048] = {};
    Sequence seq(adr_sequence_create(engine.context, &c, W, H, N, error, sizeof error), adr_sequence_destroy);
    check(adr_sequence_set_detection(seq.get(), N, matteA.data(), W, error, sizeof error) == -1, "frame past the clip refused");
    check(adr_sequence_set_detection(seq.get(), 0, matteA.data(), W - 1, error, sizeof error) == -1, "short rows refused");
    check(adr_sequence_set_detection(seq.get(), SPECK_FRAME, matteA.data(), W, error, sizeof error) == 0, "set");
    check(adr_sequence_set_detection(seq.get(), SPECK_FRAME, nullptr, W, error, sizeof error) == 0, "clear");
    std::vector<float> out(size_t(W) * H * 3);
    for (;;) {
      const int f = adr_sequence_pull(seq.get(), out.data(), size_t(W) * 12, error, sizeof error);
      check(f >= -1, "pull");
      if (f == SPECK_FRAME) break;
      if (f >= 0) continue;
      const int s = adr_sequence_next_source(seq.get());
      check(adr_sequence_push(seq.get(), rgb.data() + size_t(s) * W * H * 3, size_t(W) * 12, error, sizeof error) == 0, "push");
    }
    check(out == native, "cleared matte: native result");
    check(adr_sequence_set_detection(seq.get(), 1, matteA.data(), W, error, sizeof error) == -1, "frame already output refused");
  }
  std::cout << "engine (" << backend << "): matte replaces detection, orientation, exact composite, order independence, "
               "checkpoint resume and API checks passed\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    matteFormat();
    engineDetection(argc > 1 ? argv[1] : "cpu");
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  std::cout << "dart test passed\n";
  return 0;
}

// DART detection mattes: frame-keyed defect mattes made offline by
// tools/dart_masks.py from the official DART model, read by the effect in place
// of its own detection. Standard library only, so it is unit-tested directly.
//
// File: <folder>/frame-<N>.pgm, N = host frame number + frame offset.
// Format: binary PGM (Netpbm P5), one grey sample per pixel, rows top-down
// (row 0 is the top of the picture, as in every image file), maxval 1..65535
// (two bytes per sample, most significant first, above 255). A sample s is
// DART's soft defect probability s / maxval: 0 is clean, maxval is damaged.
// The geometry must equal the frame the effect receives: no scaling, cropping
// or flipping is ever applied.
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace dart_matte {

struct Matte {
  int width = 0, height = 0, maxval = 0;
  std::vector<uint16_t> values;  // width*height, top-down
};

inline std::string fileName(long long frame) { return "frame-" + std::to_string(frame) + ".pgm"; }
inline std::filesystem::path file(const std::string& folder, long long frame) {
  return std::filesystem::u8path(folder) / fileName(frame);
}

[[noreturn]] inline void fail(const std::string& what) { throw std::runtime_error("DART matte: " + what); }

inline Matte parsePgm(const std::string& bytes) {
  if (bytes.size() < 2 || bytes[0] != 'P' || bytes[1] != '5') fail("not a binary PGM (P5) file");
  size_t pos = 2;
  auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
  auto number = [&]() -> long long {
    for (;;) {
      if (pos >= bytes.size()) fail("truncated header");
      if (bytes[pos] == '#') {
        while (pos < bytes.size() && bytes[pos] != '\n' && bytes[pos] != '\r') ++pos;
      } else if (space(bytes[pos])) {
        ++pos;
      } else {
        break;
      }
    }
    const size_t start = pos;
    long long v = 0;
    while (pos < bytes.size() && bytes[pos] >= '0' && bytes[pos] <= '9') {
      v = v * 10 + (bytes[pos] - '0');
      if (v > 1000000) fail("header value out of range");
      ++pos;
    }
    if (pos == start) fail("header value is not a number");
    return v;
  };
  const long long w = number(), h = number(), maxval = number();
  if (pos >= bytes.size() || !space(bytes[pos])) fail("header must end with a single whitespace character");
  ++pos;
  if (w < 1 || h < 1 || w > 16384 || h > 16384) fail("dimensions out of range");
  if (maxval < 1 || maxval > 65535) fail("maxval must be 1..65535");
  const size_t bpp = maxval > 255 ? 2 : 1, samples = size_t(w) * size_t(h);
  if (bytes.size() - pos != samples * bpp) fail("pixel data size does not match the header");
  Matte m;
  m.width = int(w);
  m.height = int(h);
  m.maxval = int(maxval);
  m.values.resize(samples);
  const auto* data = reinterpret_cast<const unsigned char*>(bytes.data() + pos);
  for (size_t k = 0; k < samples; ++k) {
    const uint16_t v = bpp == 2 ? uint16_t((data[2 * k] << 8) | data[2 * k + 1]) : uint16_t(data[k]);
    if (v > maxval) fail("sample above maxval");
    m.values[k] = v;
  }
  return m;
}

// False when the file does not exist (the caller decides what a missing matte
// means). Throws when it exists but cannot be read, is malformed, or its
// geometry differs from width x height.
inline bool load(const std::filesystem::path& path, int width, int height, Matte& out) {
  std::error_code ec;
  const bool exists = std::filesystem::exists(path, ec);
  if (ec) fail("cannot check " + path.u8string() + ": " + ec.message());
  if (!exists) return false;
  if (width < 1 || height < 1 || width > 16384 || height > 16384) fail("frame dimensions out of range");
  if (!std::filesystem::is_regular_file(path, ec) || ec) fail("not a readable regular file: " + path.u8string());
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) fail("cannot open " + path.u8string());
  const auto length = in.tellg();
  const auto maxBytes = uintmax_t(width) * uintmax_t(height) * 2 + 65536;  // samples plus bounded header
  if (length < 0 || uintmax_t(length) > maxBytes) fail("file is too large for the frame (or unreadable): " + path.u8string());
  std::string bytes(static_cast<size_t>(length), '\0');
  in.seekg(0);
  if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) fail("cannot read " + path.u8string());
  try {
    out = parsePgm(bytes);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::string(e.what()) + " (" + path.u8string() + ")");
  }
  if (out.width != width || out.height != height)
    fail(path.u8string() + " is " + std::to_string(out.width) + "x" + std::to_string(out.height) +
         "; the frame is " + std::to_string(width) + "x" + std::to_string(height) +
         " (mattes are never scaled: run DART on frames of the same size)");
  return true;
}

// The repair decision: 255 where s / maxval >= threshold (and s > 0), then
// widened by `grow` pixels (square neighbourhood), 0 elsewhere. Top-down.
inline std::vector<uint8_t> binarize(const Matte& m, double threshold, int grow) {
  if (!(threshold > 0 && threshold <= 1)) fail("threshold must be in (0, 1]");
  if (grow < 0 || grow > 64) fail("grow must be 0..64 pixels");
  const int w = m.width, h = m.height;
  const double cut = threshold * m.maxval;
  std::vector<uint8_t> on(size_t(w) * h);
  for (size_t k = 0; k < on.size(); ++k) on[k] = m.values[k] > 0 && double(m.values[k]) >= cut ? 255 : 0;
  if (grow == 0) return on;
  // Separable dilation with running counts: O(pixels) for any radius.
  std::vector<uint8_t> rows(on.size());
  for (int y = 0; y < h; ++y) {
    const uint8_t* in = on.data() + size_t(y) * w;
    uint8_t* out = rows.data() + size_t(y) * w;
    int count = 0;
    for (int x = 0; x < std::min(w, grow); ++x) count += in[x] != 0;
    for (int x = 0; x < w; ++x) {
      if (x + grow < w) count += in[x + grow] != 0;
      if (x - grow - 1 >= 0) count -= in[x - grow - 1] != 0;
      out[x] = count ? 255 : 0;
    }
  }
  for (int x = 0; x < w; ++x) {
    int count = 0;
    for (int y = 0; y < std::min(h, grow); ++y) count += rows[size_t(y) * w + x] != 0;
    for (int y = 0; y < h; ++y) {
      if (y + grow < h) count += rows[size_t(y + grow) * w + x] != 0;
      if (y - grow - 1 >= 0) count -= rows[size_t(y - grow - 1) * w + x] != 0;
      on[size_t(y) * w + x] = count ? 255 : 0;
    }
  }
  return on;
}

// Exactly the source wherever the matte is 0, the cleaned picture elsewhere.
// src and cleaned: interleaved RGB, top-down, width*height*3 floats.
inline void keepSourceOutside(const std::vector<float>& src, const float* cleaned, const std::vector<uint8_t>& matte,
                              std::vector<float>& out) {
  if (src.size() != matte.size() * 3) fail("matte and picture sizes differ");
  out.resize(src.size());
  for (size_t k = 0; k < matte.size(); ++k)
    for (int c = 0; c < 3; ++c) out[k * 3 + c] = matte[k] ? cleaned[k * 3 + c] : src[k * 3 + c];
}

}  // namespace dart_matte

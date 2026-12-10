#pragma once
// SigMF recordings (https://sigmf.org): <base>.sigmf-meta (JSON) + <base>.sigmf-data (raw samples).
// Reader supports cf32_le, ci16_le and ci8 (integer types scaled to +-1). Writer emits cf32_le.
#include <fstream>
#include <string>
#include <vector>

#include "et/Types.h"

namespace et {

struct SigMFInfo {
  std::string metaPath, dataPath, datatype;
  double sampleRateHz = 0.0, frequencyHz = 0.0;
  size_t numSamples = 0;
};

// Accepts "<base>", "<base>.sigmf-meta" or "<base>.sigmf-data".
SigMFInfo readSigMFInfo(const std::string& path);

class SigMFReader {
 public:
  SigMFReader(const std::string& path, bool loop);
  const SigMFInfo& info() const { return info_; }
  // Fills n samples; past the end it wraps around (loop) or zero-fills.
  void read(cf32* dst, size_t n);

 private:
  SigMFInfo info_;
  std::ifstream f_;
  bool loop_, eof_ = false;
  size_t bytesPerSample_ = 8;
  std::vector<char> raw_;
};

class SigMFWriter {
 public:
  SigMFWriter(const std::string& basePath, double sampleRateHz, double frequencyHz, std::string description);
  ~SigMFWriter();  // writes the .sigmf-meta
  void write(const std::vector<cf32>& samples);
  size_t written() const { return n_; }
  const std::string& dataPath() const { return dataPath_; }

 private:
  std::string base_, dataPath_, description_;
  double fs_, fc_;
  std::ofstream f_;
  size_t n_ = 0;
};

}  // namespace et

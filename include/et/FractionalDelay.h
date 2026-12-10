#pragma once
// Time-varying fractional delay + arbitrary-ratio resampling.
//
// Each receiver output sample at time t_n reads the transmitter's baseband signal at
// x = (t_n - tau(t_n)) * fs_tx using a Kaiser-windowed-sinc polyphase interpolator. This one
// operation implements the propagation delay (any fraction of a sample), its time variation
// (range migration) and the tx->rx sample-rate conversion.
#include <cstdint>
#include <vector>

#include "et/Types.h"

namespace et {

class PolyphaseInterpolator {
 public:
  // cutoff in cycles per *input* sample (0.5 = Nyquist of the input).
  PolyphaseInterpolator(int numTaps, int numPhases, double cutoff, double kaiserBeta = 8.0);
  int numTaps() const { return taps_; }
  int numPhases() const { return phases_; }
  const float* phase(int p) const { return &coef_[size_t(p) * size_t(taps_)]; }

 private:
  int taps_, phases_;
  std::vector<float> coef_;
};

// Transmit-sample history addressed by absolute sample index (index 0 <-> t = 0).
// Samples outside the stored range (before t = 0 or already discarded) read as zero.
class SampleHistory {
 public:
  void append(const cf32* s, size_t n) { buf_.insert(buf_.end(), s, s + n); }
  int64_t begin() const { return start_; }
  int64_t end() const { return start_ + int64_t(buf_.size()); }
  void discardBefore(int64_t idx);
  // Band-limited interpolation at fractional absolute index x.
  cf32 interpolate(const PolyphaseInterpolator& f, double x) const;

 private:
  std::vector<cf32> buf_;
  int64_t start_ = 0;
};

}  // namespace et

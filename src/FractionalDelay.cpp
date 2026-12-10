#include "et/FractionalDelay.h"

#include <stdexcept>

namespace et {

namespace {
double besselI0(double x) {
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 64; ++k) {
    const double h = x / (2.0 * k);
    term *= h * h;
    sum += term;
    if (term < 1e-14 * sum) break;
  }
  return sum;
}
}  // namespace

PolyphaseInterpolator::PolyphaseInterpolator(int numTaps, int numPhases, double cutoff, double kaiserBeta)
    : taps_(numTaps), phases_(numPhases) {
  if (numTaps < 2 || numTaps % 2) throw std::invalid_argument("interpolator: taps must be even and >= 2");
  if (numPhases < 1) throw std::invalid_argument("interpolator: phases must be >= 1");
  if (!(cutoff > 0.0 && cutoff <= 0.5)) throw std::invalid_argument("interpolator: cutoff must be in (0, 0.5]");
  coef_.resize(size_t(taps_) * size_t(phases_));
  const double half = taps_ / 2.0;
  const double i0b = besselI0(kaiserBeta);
  for (int p = 0; p < phases_; ++p) {
    const double mu = double(p) / phases_;  // fractional part of the read position
    double sum = 0.0;
    std::vector<double> h(static_cast<size_t>(taps_), 0.0);
    for (int j = 0; j < taps_; ++j) {
      // Tap j multiplies sample floor(x) - half + 1 + j; its offset from x is:
      const double t = (j - half + 1.0) - mu;
      const double a = 2.0 * cutoff * t;
      const double sinc = std::abs(a) < 1e-12 ? 1.0 : std::sin(kPi * a) / (kPi * a);
      const double r = t / half;
      const double w = std::abs(r) <= 1.0 ? besselI0(kaiserBeta * std::sqrt(1.0 - r * r)) / i0b : 0.0;
      h[size_t(j)] = 2.0 * cutoff * sinc * w;
      sum += h[size_t(j)];
    }
    for (int j = 0; j < taps_; ++j) coef_[size_t(p) * size_t(taps_) + size_t(j)] = float(h[size_t(j)] / sum);  // unity DC gain
  }
}

void SampleHistory::discardBefore(int64_t idx) {
  int64_t drop = idx - start_;
  if (drop <= 0) return;
  drop = std::min<int64_t>(drop, int64_t(buf_.size()));
  buf_.erase(buf_.begin(), buf_.begin() + drop);
  start_ += drop;
}

cf32 SampleHistory::interpolate(const PolyphaseInterpolator& f, double x) const {
  const double fl = std::floor(x);
  int64_t i0 = int64_t(fl);
  int p = int(std::lround((x - fl) * f.numPhases()));
  if (p == f.numPhases()) {
    p = 0;
    ++i0;
  }
  const int n = f.numTaps();
  const float* h = f.phase(p);
  const int64_t first = i0 - n / 2 + 1;
  float re = 0.0f, im = 0.0f;
  if (first >= start_ && first + n <= end()) {  // fast path: whole window available
    const cf32* s = buf_.data() + (first - start_);
    for (int j = 0; j < n; ++j) {
      re += h[j] * s[j].real();
      im += h[j] * s[j].imag();
    }
  } else {
    for (int j = 0; j < n; ++j) {
      const int64_t k = first + j;
      if (k < start_ || k >= end()) continue;
      const cf32 s = buf_[size_t(k - start_)];
      re += h[j] * s.real();
      im += h[j] * s.imag();
    }
  }
  return {re, im};
}

}  // namespace et

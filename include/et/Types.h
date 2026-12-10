#pragma once
// Basic types, physical constants, small linear-algebra helpers and a counter-based RNG.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>

namespace et {

using cf32 = std::complex<float>;
using cd64 = std::complex<double>;

constexpr double kC = 299792458.0;           // speed of light [m/s]
constexpr double kBoltzmann = 1.380649e-23;  // [J/K]
constexpr double kT0 = 290.0;                // reference noise temperature [K]
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

inline double dbToLin(double db) { return std::pow(10.0, db / 10.0); }
inline double linToDb(double x) { return 10.0 * std::log10(x); }
inline double dbmToW(double dbm) { return std::pow(10.0, (dbm - 30.0) / 10.0); }
inline double wToDbm(double w) { return 10.0 * std::log10(w) + 30.0; }
inline double deg2rad(double d) { return d * kPi / 180.0; }
inline double rad2deg(double r) { return r * 180.0 / kPi; }

// exp(+j*2*pi*cycles). The integer part is removed first so that the phase of a path that
// is thousands of wavelengths long keeps full double precision.
inline cd64 phasor(double cycles) { return std::polar(1.0, kTwoPi * (cycles - std::floor(cycles))); }

struct Vec3 {
  double x = 0.0, y = 0.0, z = 0.0;
  constexpr Vec3() = default;
  constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator-() const { return {-x, -y, -z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  Vec3& operator+=(const Vec3& o) {
    x += o.x; y += o.y; z += o.z;
    return *this;
  }
};
inline Vec3 operator*(double s, const Vec3& v) { return v * s; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalized(const Vec3& v) {
  const double n = norm(v);
  return n > 0.0 ? v * (1.0 / n) : Vec3{};
}

// Unit vector from azimuth (CCW from +x / East) and elevation (up from horizontal).
inline Vec3 dirFromAzEl(double azRad, double elRad) {
  return {std::cos(elRad) * std::cos(azRad), std::cos(elRad) * std::sin(azRad), std::sin(elRad)};
}

// Rodrigues rotation of v about the unit axis k by angle a [rad].
inline Vec3 rotateAboutAxis(const Vec3& v, const Vec3& k, double a) {
  const double c = std::cos(a), s = std::sin(a);
  return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

struct Mat3 {
  std::array<double, 9> m{1, 0, 0, 0, 1, 0, 0, 0, 1};  // row-major
  Vec3 operator*(const Vec3& v) const {
    return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z,
            m[6] * v.x + m[7] * v.y + m[8] * v.z};
  }
  Mat3 operator*(const Mat3& o) const {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        r.m[3 * i + j] = m[3 * i] * o.m[j] + m[3 * i + 1] * o.m[3 + j] + m[3 * i + 2] * o.m[6 + j];
    return r;
  }
  Mat3 transposed() const { return Mat3{{m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]}}; }
};

// World frame: ENU (x East, y North, z Up). Body frame: FLU (x forward, y left, z up).
// yaw: CCW about +z from East; pitch: positive nose-up; roll: positive right-wing-down.
inline Mat3 bodyToWorldRotation(double yaw, double pitch, double roll) {
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cp = std::cos(-pitch), sp = std::sin(-pitch);
  const double cr = std::cos(roll), sr = std::sin(roll);
  const Mat3 rz{{cy, -sy, 0, sy, cy, 0, 0, 0, 1}};
  const Mat3 ry{{cp, 0, sp, 0, 1, 0, -sp, 0, cp}};
  const Mat3 rx{{1, 0, 0, 0, cr, -sr, 0, sr, cr}};
  return rz * ry * rx;
}

// Counter-based RNG: the same (seed, a, b) always yields the same number, independent of call
// order. Used for RCS fluctuations so that every link observing a target at the same instant
// sees the same draw, and runs are reproducible.
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline double hashUniform(uint64_t seed, uint64_t a, uint64_t b) {  // in (0, 1)
  const uint64_t h = splitmix64(seed ^ splitmix64(a + 0x632BE59BD9B4E019ull * splitmix64(b)));
  return (double(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
inline double hashGaussian(uint64_t seed, uint64_t a, uint64_t b) {  // N(0,1), Box-Muller
  const double u1 = hashUniform(seed, a, 2 * b), u2 = hashUniform(seed, a, 2 * b + 1);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}
inline uint64_t fnv1a(const char* s) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (; *s; ++s) h = (h ^ uint64_t(uint8_t(*s))) * 0x100000001b3ull;
  return h;
}

}  // namespace et

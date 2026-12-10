#pragma once
// Propagation building blocks used per link: path-loss models and RCS profiles.
#include <memory>
#include <string>
#include <vector>

#include "et/Types.h"

namespace et {

// Path loss for one hop (direct link, tx->target, or target->rx).
struct PathLossModel {
  enum class Kind { FreeSpace, LogDistance } kind = Kind::FreeSpace;
  double exponent = 2.0;     // log-distance exponent n
  double refDistanceM = 1.0; // log-distance reference d0 (free-space loss up to d0)
  double extraLossDb = 0.0;  // fixed additional loss per hop (cables, polarisation, ...)

  // Loss in dB (>= 0 means attenuation). Distances below d0 (or one wavelength) are clamped.
  double lossDb(double distanceM, double freqHz) const {
    const double lambda = kC / freqHz;
    auto fspl = [&](double d) { return 20.0 * std::log10(4.0 * kPi * d / lambda); };
    if (kind == Kind::FreeSpace) return fspl(std::max(distanceM, lambda)) + extraLossDb;
    const double d0 = std::max(refDistanceM, lambda);
    return fspl(d0) + 10.0 * exponent * std::log10(std::max(distanceM, d0) / d0) + extraLossDb;
  }
};

// Regular azimuth/elevation grid of dB values, read from CSV rows "az_deg, el_deg, value_db"
// ('#' comments allowed). One row = constant. Bilinear interpolation in dB; azimuth periodic,
// elevation clamped. Shared by RCS profiles and antenna patterns.
class AzElTable {
 public:
  static std::shared_ptr<AzElTable> load(const std::string& path);
  double valueDb(double azDeg, double elDeg) const;
  bool constant() const { return val_.size() == 1; }
  double maxDb() const;
  std::string describe() const;

 private:
  std::vector<double> az_, el_, val_;  // val_[iEl * az_.size() + iAz]
  std::string path_;
};

// RCS profile: az/el table in dBsm. az/el describe the aspect, i.e. the direction from the target
// toward the radar in the target body frame (az = 0 nose-on, CCW positive; el positive up). For
// bistatic geometries the incident/scattered bisector is used.
class RcsProfile {
 public:
  static std::shared_ptr<RcsProfile> load(const std::string& path);
  // Body-frame unit vectors toward the transmitter and the receiver -> RCS [m^2].
  double sigmaM2(const Vec3& toTxBody, const Vec3& toRxBody) const;
  std::string describe() const { return table_->describe(); }

 private:
  std::shared_ptr<AzElTable> table_;
};

// Antenna: isotropic with a fixed gain, or a gain pattern (az/el table in dBi, az = 0 on boresight,
// el positive up) mounted with its boresight at a compass bearing (clockwise from North) and tilt
// (positive up). Polarisation is not modelled (co-polarised links assumed).
class Antenna {
 public:
  static Antenna isotropic(double gainDbi);
  static Antenna fromPattern(const std::string& path, double bearingDeg, double tiltDeg);
  // Gain toward a world-frame (ENU) unit direction pointing away from the antenna.
  double gainDbi(const Vec3& dirWorld) const;
  std::string describe() const;

 private:
  double isoDbi_ = 0.0, bearingDeg_ = 0.0, tiltDeg_ = 0.0;
  std::shared_ptr<AzElTable> pattern_;
  Mat3 worldToAntenna_;
};

}  // namespace et

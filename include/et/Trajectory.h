#pragma once
// Node trajectories. Missions are read from QGroundControl waypoint files (QGC WPL 110, the
// format QGC's "Save to File (.waypoints)" writes) and converted to a time-tagged local ENU path.
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "et/Types.h"

namespace et {

struct Geodetic {
  double latDeg = 0.0, lonDeg = 0.0, altM = 0.0;  // altitude above the ellipsoid (MSL used as-is)
};

// WGS-84 geodetic -> local East-North-Up about `origin` (exact, via ECEF).
inline Vec3 geodeticToEnu(const Geodetic& p, const Geodetic& origin) {
  constexpr double a = 6378137.0, f = 1.0 / 298.257223563, e2 = f * (2.0 - f);
  auto ecef = [&](const Geodetic& g) {
    const double lat = deg2rad(g.latDeg), lon = deg2rad(g.lonDeg);
    const double N = a / std::sqrt(1.0 - e2 * std::sin(lat) * std::sin(lat));
    return Vec3{(N + g.altM) * std::cos(lat) * std::cos(lon), (N + g.altM) * std::cos(lat) * std::sin(lon),
                (N * (1.0 - e2) + g.altM) * std::sin(lat)};
  };
  const Vec3 d = ecef(p) - ecef(origin);
  const double lat0 = deg2rad(origin.latDeg), lon0 = deg2rad(origin.lonDeg);
  const double sl = std::sin(lat0), cl = std::cos(lat0), so = std::sin(lon0), co = std::cos(lon0);
  return {-so * d.x + co * d.y, -sl * co * d.x - sl * so * d.y + cl * d.z, cl * co * d.x + cl * so * d.y + sl * d.z};
}

struct KinState {
  Vec3 pos;  // ENU [m]
  Vec3 vel;  // [m/s]
};

class Trajectory {
 public:
  virtual ~Trajectory() = default;
  virtual KinState at(double t) const = 0;
};

// Piecewise-linear path through time-tagged points; holds position outside the time span.
class WaypointTrajectory final : public Trajectory {
 public:
  WaypointTrajectory(std::vector<double> times, std::vector<Vec3> points) : t_(std::move(times)), p_(std::move(points)) {
    if (t_.empty() || t_.size() != p_.size()) throw std::invalid_argument("trajectory: need matching times/points");
    for (size_t i = 1; i < t_.size(); ++i)
      if (!(t_[i] > t_[i - 1])) throw std::invalid_argument("trajectory: times must increase");
  }
  KinState at(double t) const override {
    if (t <= t_.front()) return {p_.front(), {}};
    if (t >= t_.back()) return {p_.back(), {}};
    const size_t i = size_t(std::upper_bound(t_.begin(), t_.end(), t) - t_.begin()) - 1;
    const Vec3 v = (p_[i + 1] - p_[i]) * (1.0 / (t_[i + 1] - t_[i]));
    return {p_[i] + v * (t - t_[i]), v};
  }
  const std::vector<double>& times() const { return t_; }
  const std::vector<Vec3>& points() const { return p_; }

 private:
  std::vector<double> t_;
  std::vector<Vec3> p_;
};

struct MissionOptions {
  double cruiseSpeedMps = 10.0;  // until a DO_CHANGE_SPEED item changes it
  double climbRateMps = 3.0;     // TAKEOFF / LAND / RTL descent
  double startTimeS = 0.0;       // node waits at home until this time
};

// Supported items: 16 NAV_WAYPOINT (param1 = hold s), 19 NAV_LOITER_TIME (param1 = s),
// 20 NAV_RETURN_TO_LAUNCH, 21 NAV_LAND, 22 NAV_TAKEOFF, 178 DO_CHANGE_SPEED (param2 = m/s).
// Frame 0 = absolute (MSL) altitude, frames 3/10 = relative to home. A file with only the home
// line (index 0) is a fixed node. Turns are instantaneous (piecewise-linear path).
std::shared_ptr<WaypointTrajectory> loadQgcMission(const std::string& path, const Geodetic& origin,
                                                   const MissionOptions& opt);

}  // namespace et

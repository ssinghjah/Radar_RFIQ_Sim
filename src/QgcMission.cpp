#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "et/Trajectory.h"

namespace et {

namespace {
struct MissionItem {
  int index, frame, command;
  double p[4], lat, lon, alt;
};
}  // namespace

std::shared_ptr<WaypointTrajectory> loadQgcMission(const std::string& path, const Geodetic& origin,
                                                   const MissionOptions& opt) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open trajectory " + path);
  std::string line;
  if (!std::getline(f, line) || line.rfind("QGC WPL", 0) != 0)
    throw std::runtime_error(path + ": not a QGC WPL waypoint file (first line must be 'QGC WPL 110')");

  std::map<int, MissionItem> items;
  int lineNo = 1;
  while (std::getline(f, line)) {
    ++lineNo;
    std::istringstream ss(line);
    MissionItem it{};
    int current = 0, autocontinue = 1;
    if (!(ss >> it.index)) continue;  // blank line
    if (!(ss >> current >> it.frame >> it.command >> it.p[0] >> it.p[1] >> it.p[2] >> it.p[3] >> it.lat >> it.lon >>
          it.alt >> autocontinue))
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": expected 12 fields");
    items[it.index] = it;
  }
  if (!items.count(0)) throw std::runtime_error(path + ": missing home item (index 0)");

  const MissionItem& home = items.at(0);
  const double homeAlt = home.alt;
  auto enu = [&](double lat, double lon, double altMsl) { return geodeticToEnu({lat, lon, altMsl}, origin); };

  std::vector<double> ts{0.0};
  std::vector<Vec3> ps{enu(home.lat, home.lon, homeAlt)};
  double t = 0.0, lat = home.lat, lon = home.lon, alt = homeAlt, speed = opt.cruiseSpeedMps;
  auto push = [&](double tNew, const Vec3& p) {
    if (tNew > ts.back() + 1e-9) {
      ts.push_back(tNew);
      ps.push_back(p);
    }
  };
  auto hold = [&](double seconds) {
    if (seconds > 0.0) push(t += seconds, ps.back());
  };
  auto moveTo = [&](double la, double lo, double al, double rate) {
    const Vec3 target = enu(la, lo, al);
    const double d = norm(target - ps.back());
    lat = la, lon = lo, alt = al;
    if (d < 1e-6) return;
    if (!(rate > 0.0)) throw std::runtime_error(path + ": speed/climb rate must be > 0");
    push(t += d / rate, target);
  };

  hold(opt.startTimeS);
  for (const auto& [idx, it] : items) {
    if (idx == 0) continue;
    const double itemAlt = (it.frame == 0) ? it.alt : homeAlt + it.alt;
    const bool hasLatLon = !(it.lat == 0.0 && it.lon == 0.0);
    switch (it.command) {
      case 178:  // DO_CHANGE_SPEED
        if (it.p[1] > 0.0) speed = it.p[1];
        break;
      case 22:  // NAV_TAKEOFF: vertical climb at the current position
        moveTo(lat, lon, itemAlt, opt.climbRateMps);
        break;
      case 16:  // NAV_WAYPOINT
      case 19:  // NAV_LOITER_TIME
        moveTo(hasLatLon ? it.lat : lat, hasLatLon ? it.lon : lon, itemAlt, speed);
        hold(it.p[0]);
        break;
      case 21:  // NAV_LAND
        if (hasLatLon) moveTo(it.lat, it.lon, alt, speed);
        moveTo(lat, lon, homeAlt, opt.climbRateMps);
        break;
      case 20:  // NAV_RETURN_TO_LAUNCH
        moveTo(home.lat, home.lon, alt, speed);
        moveTo(home.lat, home.lon, homeAlt, opt.climbRateMps);
        break;
      default:
        std::cerr << "warning: " << path << ": mission item " << idx << " command " << it.command << " ignored\n";
    }
  }
  return std::make_shared<WaypointTrajectory>(ts, ps);
}

}  // namespace et

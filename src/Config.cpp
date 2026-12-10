#include "et/Config.h"

#include <filesystem>
#include <stdexcept>

#include "et/Json.h"

namespace et {

namespace {
std::string resolve(const std::string& baseFile, const std::string& p) {
  if (p.empty()) return p;
  const std::filesystem::path q(p);
  if (q.is_absolute()) return p;
  return (std::filesystem::path(baseFile).parent_path() / q).lexically_normal().string();
}
}  // namespace

GlobalConfig loadGlobalConfig(const std::string& path) {
  const Json j = Json::parseFile(path);
  GlobalConfig g;
  g.sourcePath = path;

  const Json& sim = j["simulation"];
  g.durationS = sim["duration_s"].num();
  if (sim.has("step_s") && sim["step_s"].isString()) {
    if (sim["step_s"].str() != "auto") throw std::runtime_error(path + ": step_s must be a number or \"auto\"");
    g.autoStep = true;
    g.stepS = sim.num("target_step_s", 1e-3);
  } else {
    g.autoStep = false;
    g.stepS = sim.num("step_s", 1e-3);
  }
  g.outputDir = resolve(path, sim.str("output_dir", "out"));
  g.seed = uint64_t(sim.num("seed", 1));

  const Json& o = j["origin"];
  g.origin = {o["lat_deg"].num(), o["lon_deg"].num(), o.num("alt_m", 0.0)};

  if (j.has("channel")) {
    const Json& c = j["channel"];
    const std::string pl = c.str("path_loss_model", "free_space");
    if (pl == "free_space") g.pathLoss.kind = PathLossModel::Kind::FreeSpace;
    else if (pl == "log_distance") g.pathLoss.kind = PathLossModel::Kind::LogDistance;
    else throw std::runtime_error(path + ": path_loss_model must be free_space or log_distance");
    g.pathLoss.exponent = c.num("path_loss_exponent", 2.0);
    g.pathLoss.refDistanceM = c.num("reference_distance_m", 1.0);
    g.pathLoss.extraLossDb = c.num("extra_loss_db", 0.0);
    g.noise = c.boolean("noise", true);
    g.noiseTemperatureK = c.num("noise_temperature_k", 290.0);
    g.interpTaps = int(c.num("interp_taps", 32));
    g.lightTimeCorrection = c.boolean("light_time_correction", true);
    g.maxPathDelayS = c.num("max_path_delay_s", 1e-3);
  }
  if (j.has("logging")) {
    const Json& l = j["logging"];
    g.logPathLoss = l.boolean("path_loss", true);
    g.logPhaseDoppler = l.boolean("phase_doppler", true);
    g.logTrajectories = l.boolean("trajectories", true);
    g.logIntervalS = l.num("interval_s", 0.0);
  }
  const Json& nodes = j["nodes"];
  for (size_t i = 0; i < nodes.size(); ++i) g.nodeFiles.push_back(resolve(path, nodes.at(i).str()));
  if (g.nodeFiles.empty()) throw std::runtime_error(path + ": no nodes listed");
  return g;
}

NodeConfig loadNodeConfig(const std::string& path) {
  const Json j = Json::parseFile(path);
  NodeConfig n;
  n.sourcePath = path;
  n.name = j["name"].str();
  n.id = int(j["id"].num());
  const std::string type = j.str("type", "radio");
  if (type != "radio" && type != "rcs") throw std::runtime_error(path + ": type must be \"radio\" or \"rcs\"");
  n.isRcs = (type == "rcs");
  n.trajectoryFile = resolve(path, j["trajectory_file"].str());
  n.mission.cruiseSpeedMps = j.num("cruise_speed_mps", 10.0);
  n.mission.climbRateMps = j.num("climb_rate_mps", 3.0);
  n.mission.startTimeS = j.num("start_time_s", 0.0);
  n.yawDeg = j.num("yaw_deg", 0.0);
  n.rcsFile = resolve(path, j.str("rcs_file", ""));
  if (n.isRcs && n.rcsFile.empty()) throw std::runtime_error(path + ": type \"rcs\" needs rcs_file");

  if (j.has("tx") && !j["tx"].isNull()) {
    const Json& t = j["tx"];
    n.tx.enabled = t.boolean("enabled", true);
    n.tx.iqFile = resolve(path, t["iq_file"].str());
    n.tx.loop = t.boolean("loop", true);
    n.tx.freqHz = t["frequency_hz"].num();
    n.tx.rateHz = t["sample_rate_hz"].num();
    n.tx.powerDbm = t.num("power_dbm", 30.0);
    n.tx.gainDbi = t.num("antenna_gain_dbi", 0.0);
    n.tx.patternFile = resolve(path, t.str("antenna_pattern_file", ""));
    n.tx.bearingDeg = t.num("antenna_bearing_deg", 0.0);
    n.tx.tiltDeg = t.num("antenna_tilt_deg", 0.0);
  }
  if (j.has("rx") && !j["rx"].isNull()) {
    const Json& r = j["rx"];
    n.rx.enabled = r.boolean("enabled", true);
    n.rx.freqHz = r["frequency_hz"].num();
    n.rx.rateHz = r["sample_rate_hz"].num();
    n.rx.gainDbi = r.num("antenna_gain_dbi", 0.0);
    n.rx.patternFile = resolve(path, r.str("antenna_pattern_file", ""));
    n.rx.bearingDeg = r.num("antenna_bearing_deg", 0.0);
    n.rx.tiltDeg = r.num("antenna_tilt_deg", 0.0);
    n.rx.noiseFigureDb = r.num("noise_figure_db", 5.0);
  }
  return n;
}

}  // namespace et

#pragma once
// Configuration: one global JSON file plus one JSON file per node. Relative paths inside a file
// are resolved against that file's directory.
#include <string>
#include <vector>

#include "et/Propagation.h"
#include "et/Trajectory.h"

namespace et {

struct GlobalConfig {
  std::string sourcePath;
  double durationS = 1.0;
  bool autoStep = true;       // derive the step from the sample rates (see Controller)
  double stepS = 1e-3;        // explicit step, or the target step when autoStep is set
  std::string outputDir = "out";
  uint64_t seed = 1;
  Geodetic origin;            // ENU origin for all trajectories

  PathLossModel pathLoss;
  bool noise = true;
  double noiseTemperatureK = 290.0;
  int interpTaps = 32;        // fractional-delay / resampling interpolator length
  bool lightTimeCorrection = true;
  double maxPathDelayS = 1e-3;

  bool logPathLoss = true;     // path_loss.csv: per link (direct, tx->target, target->rx, echo total)
  bool logPhaseDoppler = true; // phase_doppler.csv: distance-based phase per link, Doppler per pair
  bool logTrajectories = true; // trajectories.csv
  double logIntervalS = 0.0;   // 0 = every step

  std::vector<std::string> nodeFiles;
};

struct NodeConfig {
  std::string sourcePath, name;
  int id = 0;
  bool isRcs = false;          // "type": "rcs" (radar target) or "radio" (non-RCS)
  std::string trajectoryFile;  // QGC WPL 110 .waypoints
  MissionOptions mission;
  double yawDeg = 0.0;         // heading when not moving (otherwise follows velocity)
  std::string rcsFile;         // required for type "rcs"

  struct Tx {
    bool enabled = false;
    std::string iqFile;        // SigMF recording
    bool loop = true;
    double freqHz = 0, rateHz = 0, powerDbm = 30, gainDbi = 0;
    std::string patternFile;           // az/el gain table [dBi]; empty = isotropic with gainDbi
    double bearingDeg = 0, tiltDeg = 0;  // boresight: compass bearing (CW from North), tilt (up)
  } tx;
  struct Rx {
    bool enabled = false;
    double freqHz = 0, rateHz = 0, gainDbi = 0, noiseFigureDb = 5;
    std::string patternFile;
    double bearingDeg = 0, tiltDeg = 0;
  } rx;
};

GlobalConfig loadGlobalConfig(const std::string& path);
NodeConfig loadNodeConfig(const std::string& path);

}  // namespace et

// echo_twin: standalone radar digital twin (direct links + EchoLink triplets).
//   echo_twin <global_config.json>
//
// Main controller: loads the global and node configs, QGC trajectories, RCS profiles and SigMF
// transmit recordings, builds the direct links and echo links, then loops over time steps. Each
// step it gives the channel engine the node locations, links, RCS profiles and the I/Q every
// transmitter sent during the step; the engine writes every receiver's I/Q.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

#include "et/ChannelEngine.h"
#include "et/Config.h"
#include "et/SigMF.h"

using namespace et;

namespace {

bool bandsOverlap(double f1, double b1, double f2, double b2) {
  return std::min(f1 + b1 / 2, f2 + b2 / 2) > std::max(f1 - b1 / 2, f2 - b2 / 2);
}

// Step so that every tx and rx sample rate gives a whole number of samples per step: a multiple of
// 1/gcd(rates) closest to the target. Every I/Q sample is then consumed at its own sampling instant.
double resolveStep(const GlobalConfig& g, const std::vector<NodeInfo>& nodes) {
  std::vector<double> rates;
  for (const auto& n : nodes) {
    if (n.hasTx) rates.push_back(n.txRateHz);
    if (n.hasRx) rates.push_back(n.rxRateHz);
  }
  if (rates.empty()) return g.stepS;
  auto samplesOk = [&](double step) {
    for (double r : rates)
      if (std::abs(step * r - std::round(step * r)) > 1e-6) return false;
    return true;
  };
  if (!g.autoStep) {
    if (!samplesOk(g.stepS)) throw std::runtime_error("step_s does not give an integer number of samples at every sample rate; use \"auto\"");
    return g.stepS;
  }
  long long gcd = 0;
  for (double r : rates) {
    if (std::abs(r - std::round(r)) > 1e-6) throw std::runtime_error("auto step needs integer sample rates");
    gcd = std::gcd(gcd, (long long)std::llround(r));
  }
  const double base = 1.0 / double(gcd);
  return base * std::max(1.0, std::round(g.stepS / base));
}

NodeState stateAt(const Trajectory& tr, double t, double& lastYaw) {
  const KinState k = tr.at(t);
  if (std::hypot(k.vel.x, k.vel.y) > 0.5) lastYaw = std::atan2(k.vel.y, k.vel.x);  // nose follows velocity
  return {k.pos, k.vel, lastYaw};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: echo_twin <global_config.json>\n";
    return 2;
  }
  try {
    const GlobalConfig g = loadGlobalConfig(argv[1]);
    std::filesystem::create_directories(g.outputDir);

    // ---- nodes: config, trajectory, RCS profile, transmit recording
    std::vector<NodeConfig> cfg;
    std::vector<NodeInfo> nodes;
    std::vector<std::shared_ptr<WaypointTrajectory>> traj;
    std::map<int, std::unique_ptr<SigMFReader>> txSrc;
    std::set<int> ids;
    for (const auto& f : g.nodeFiles) {
      NodeConfig c = loadNodeConfig(f);
      if (!ids.insert(c.id).second) throw std::runtime_error("duplicate node id " + std::to_string(c.id));
      NodeInfo n;
      n.index = int(nodes.size());
      n.id = c.id;
      n.name = c.name;
      n.hasTx = c.tx.enabled;
      n.hasRx = c.rx.enabled;
      n.txFreqHz = c.tx.freqHz, n.txRateHz = c.tx.rateHz, n.txPowerDbm = c.tx.powerDbm;
      n.rxFreqHz = c.rx.freqHz, n.rxRateHz = c.rx.rateHz, n.rxNoiseFigureDb = c.rx.noiseFigureDb;
      auto antenna = [](const std::string& file, double gain, double bearing, double tilt) {
        return file.empty() ? Antenna::isotropic(gain) : Antenna::fromPattern(file, bearing, tilt);
      };
      n.txAntenna = antenna(c.tx.patternFile, c.tx.gainDbi, c.tx.bearingDeg, c.tx.tiltDeg);
      n.rxAntenna = antenna(c.rx.patternFile, c.rx.gainDbi, c.rx.bearingDeg, c.rx.tiltDeg);
      if (c.isRcs) n.rcs = RcsProfile::load(c.rcsFile);
      if (n.hasTx) {
        auto rd = std::make_unique<SigMFReader>(c.tx.iqFile, c.tx.loop);
        if (std::abs(rd->info().sampleRateHz - n.txRateHz) > 1e-6 * n.txRateHz)
          throw std::runtime_error(c.name + ": SigMF sample rate differs from tx sample_rate_hz");
        txSrc[n.index] = std::move(rd);
      }
      traj.push_back(loadQgcMission(c.trajectoryFile, g.origin, c.mission));
      nodes.push_back(n);
      cfg.push_back(c);
    }

    // ---- links: direct tx->rx pairs and (tx, rcs, rx) echo triplets with overlapping bands
    std::vector<DirectLink> direct;
    std::vector<EchoLink> echoes;
    for (const auto& tx : nodes) {
      if (!tx.hasTx) continue;
      for (const auto& rx : nodes) {
        if (!rx.hasRx || !bandsOverlap(tx.txFreqHz, tx.txRateHz, rx.rxFreqHz, rx.rxRateHz)) continue;
        if (tx.index != rx.index) direct.push_back({tx.index, rx.index});
        for (const auto& tg : nodes)
          if (tg.rcs && tg.index != tx.index && tg.index != rx.index) echoes.push_back({tx.index, tg.index, rx.index});
      }
    }

    const double step = resolveStep(g, nodes);
    const int64_t steps = std::llround(g.durationS / step);

    std::cout << "Nodes:\n";
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      std::cout << "  " << n.name << " (id " << n.id << ", " << (n.rcs ? "rcs" : "radio") << ")"
                << (n.hasTx ? " TX" : "") << (n.hasRx ? " RX" : "");
      if (n.rcs) std::cout << "  RCS " << n.rcs->describe();
      if (n.hasTx) std::cout << "\n    tx antenna: " << n.txAntenna.describe();
      if (n.hasRx) std::cout << "\n    rx antenna: " << n.rxAntenna.describe();
      std::cout << "\n    trajectory: " << traj[i]->points().size() << " points, "
                << traj[i]->times().back() << " s  (" << cfg[i].trajectoryFile << ")\n";
    }
    std::cout << "Direct links: " << direct.size() << "\n";
    for (const auto& l : direct) std::cout << "  " << nodes[size_t(l.tx)].name << " -> " << nodes[size_t(l.rx)].name << "\n";
    std::cout << "Echo links:   " << echoes.size() << "\n";
    for (const auto& l : echoes)
      std::cout << "  " << nodes[size_t(l.tx)].name << " -> " << nodes[size_t(l.target)].name << " -> "
                << nodes[size_t(l.rx)].name << (l.tx == l.rx ? "  (monostatic)" : "  (bistatic)") << "\n";
    std::cout << "Step " << step * 1e3 << " ms x " << steps << " steps\n";

    // ---- engine, receiver outputs, logs
    EngineSettings es;
    es.pathLoss = g.pathLoss;
    es.noise = g.noise;
    es.noiseTemperatureK = g.noiseTemperatureK;
    es.interpTaps = g.interpTaps;
    es.lightTimeCorrection = g.lightTimeCorrection;
    es.maxPathDelayS = g.maxPathDelayS;
    es.logIntervalS = g.logIntervalS;
    es.seed = g.seed;
    ChannelEngine engine(es);
    for (const auto& n : nodes)
      if (n.hasRx)
        engine.SetReceiverOutput(n.index, std::make_unique<SigMFWriter>(g.outputDir + "/" + n.name + "_rx", n.rxRateHz,
                                                                        n.rxFreqHz, "echo_twin receiver " + n.name));
    std::ofstream plLog, pdLog, trLog;
    if (g.logPathLoss) plLog.open(g.outputDir + "/path_loss.csv");
    if (g.logPhaseDoppler) pdLog.open(g.outputDir + "/phase_doppler.csv");
    engine.SetLogs(g.logPathLoss ? &plLog : nullptr, g.logPhaseDoppler ? &pdLog : nullptr);
    if (g.logTrajectories) {
      trLog.open(g.outputDir + "/trajectories.csv");
      trLog << "time_s,node,x_east_m,y_north_m,z_up_m,vx,vy,vz,yaw_deg\n" << std::setprecision(10);
    }

    // ---- main loop
    std::vector<double> yaw(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) yaw[i] = deg2rad(cfg[i].yawDeg);
    std::vector<NodeState> cur(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) cur[i] = stateAt(*traj[i], 0.0, yaw[i]);
    double nextTrajLog = 0.0;
    const auto wall0 = std::chrono::steady_clock::now();
    for (int64_t k = 0; k < steps; ++k) {
      StepInput in;
      in.step = k;
      in.t0 = double(k) * step;
      in.t1 = double(k + 1) * step;
      in.nodes = &nodes;
      in.directLinks = &direct;
      in.echoLinks = &echoes;
      in.statesAtT0 = cur;
      in.statesAtT1.resize(nodes.size());
      for (size_t i = 0; i < nodes.size(); ++i) in.statesAtT1[i] = stateAt(*traj[i], in.t1, yaw[i]);
      for (auto& [idx, rd] : txSrc) {
        auto& v = in.txIq[idx];
        v.resize(size_t(std::llround(step * nodes[size_t(idx)].txRateHz)));
        rd->read(v.data(), v.size());
      }
      engine.ProcessStep(in);

      if (g.logTrajectories && in.t0 + 1e-12 >= nextTrajLog) {
        nextTrajLog = in.t0 + std::max(g.logIntervalS, step);
        for (size_t i = 0; i < nodes.size(); ++i)
          trLog << in.t0 << ',' << nodes[i].name << ',' << cur[i].pos.x << ',' << cur[i].pos.y << ',' << cur[i].pos.z
                << ',' << cur[i].vel.x << ',' << cur[i].vel.y << ',' << cur[i].vel.z << ',' << rad2deg(cur[i].yawRad) << '\n';
      }
      cur = in.statesAtT1;
      if ((k + 1) % std::max<int64_t>(1, steps / 10) == 0)
        std::cout << "  " << std::setw(3) << (100 * (k + 1)) / steps << "%  t = " << in.t1 << " s\n" << std::flush;
    }
    engine.Flush();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    std::cout << "Simulated " << double(steps) * step << " s in " << wall << " s; outputs in " << g.outputDir << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}

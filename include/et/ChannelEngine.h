#pragma once
// Channel engine. Each step the controller hands it everything needed to compute the received
// I/Q at every receiver: node descriptions (incl. RCS profiles), node locations at the step
// boundaries, the direct links and echo links, and the I/Q each transmitter sent in the step.
//
// Per link the engine computes antenna gains (pattern toward the far end), path loss,
// distance-based phase and Doppler:
//   direct link   tx -> rx                      : PL(R),  phi = -2 pi f R / c,  fD = -(f/c) dR/dt
//   echo link     hop 1  tx -> target           : PL(R1), phi1,                 fD1
//                 reflection                    : G_sigma = 10 log10(4 pi sigma / lambda^2)
//                 hop 2  target -> rx           : PL(R2), phi2,                 fD2
// and renders y += sqrt(Pt Gt Gr) 10^(-L/20) s(t - tau) e^{j phi}, with, for an echo,
// L = PL1 + PL2 - G_sigma, tau = (R1 + R2)/c, phi = phi1 + phi2 (cascade of the two hop channels;
// one band-limited read of the tx signal at the total delay instead of resampling twice). With free
// space this reduces to the bistatic radar equation.
//
// Every sample is processed at its own time instant: distances are evaluated at the step
// boundaries and interpolated linearly per sample, so delay and phase advance sample by sample and
// Doppler is the per-step rate of change of distance (phase-continuous across steps).
//
// Pipeline: the interpolator reads a few samples past the delayed position, so the receiver
// window of step k is rendered when step k+1 arrives (one-step latency, exact timestamps).
// Flush() renders the final window.
#include <map>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <vector>

#include "et/FractionalDelay.h"
#include "et/Propagation.h"
#include "et/SigMF.h"

namespace et {

struct NodeInfo {
  int index = -1;  // position in the node vector
  int id = 0;
  std::string name;
  bool hasTx = false, hasRx = false;
  double txFreqHz = 0, txRateHz = 0, txPowerDbm = 0;
  double rxFreqHz = 0, rxRateHz = 0, rxNoiseFigureDb = 0;
  Antenna txAntenna, rxAntenna;  // gain toward the far end of each link (pattern + pointing)
  std::shared_ptr<const RcsProfile> rcs;  // set for RCS (radar target) nodes
};

struct NodeState {
  Vec3 pos, vel;        // ENU
  double yawRad = 0.0;  // body heading (for the RCS aspect)
};

struct DirectLink { int tx, rx; };          // node indices
struct EchoLink { int tx, target, rx; };    // tx == rx: monostatic

struct StepInput {
  int64_t step = 0;
  double t0 = 0.0, t1 = 0.0;  // the step covers [t0, t1)
  const std::vector<NodeInfo>* nodes = nullptr;
  const std::vector<DirectLink>* directLinks = nullptr;
  const std::vector<EchoLink>* echoLinks = nullptr;
  std::vector<NodeState> statesAtT0, statesAtT1;  // node locations at the step boundaries
  std::map<int, std::vector<cf32>> txIq;          // tx node index -> I/Q sent during [t0, t1)
};

struct EngineSettings {
  PathLossModel pathLoss;
  bool noise = true;
  double noiseTemperatureK = 290.0;
  int interpTaps = 32;
  bool lightTimeCorrection = true;
  double maxPathDelayS = 1e-3;
  double logIntervalS = 0.0;
  uint64_t seed = 1;
};

class ChannelEngine {
 public:
  explicit ChannelEngine(EngineSettings s) : s_(s) {}
  void SetReceiverOutput(int rxIndex, std::unique_ptr<SigMFWriter> w) { out_[rxIndex] = std::move(w); }
  void SetLogs(std::ostream* pathLoss, std::ostream* phaseDoppler);
  int lookaheadSamples(double fsTx, double fsRx);

  void ProcessStep(const StepInput& in);
  void Flush();

 private:
  struct Hop {
    double R = 0, rate = 0, lossDb = 0;  // distance, dR/dt, path loss
  };
  struct LinkGeom {
    Hop hop[2];
    int nHops = 1;
    double fHz = 0, rcsM2 = 0, reflGainDb = 0, totalLossDb = 0, amp = 0;
    double txGainDb = 0, rxGainDb = 0;  // antenna gains toward the far end of the link
    double path() const { return nHops == 1 ? hop[0].R : hop[0].R + hop[1].R; }
  };
  struct Window {  // a step whose receiver output is still to be rendered
    double t0 = 0, t1 = 0;
    std::vector<NodeState> s0, s1;
  };

  LinkGeom directGeom(const NodeInfo& tx, const NodeInfo& rx, const NodeState& sTx, const NodeState& sRx) const;
  LinkGeom echoGeom(const NodeInfo& tx, const NodeInfo& tg, const NodeInfo& rx, const NodeState& sTx,
                    const NodeState& sTg, const NodeState& sRx) const;
  void renderWindow(const Window& w);
  void renderPath(int txIdx, int rxIdx, const LinkGeom& a, const LinkGeom& b, const Window& w, const std::string& label);
  void logWindow(const Window& w);
  const PolyphaseInterpolator& interpolator(double fsTx, double fsRx);

  EngineSettings s_;
  const std::vector<NodeInfo>* nodes_ = nullptr;
  const std::vector<DirectLink>* direct_ = nullptr;
  const std::vector<EchoLink>* echo_ = nullptr;
  std::map<int, SampleHistory> hist_;
  std::map<int, size_t> lastBlock_;
  std::map<int, std::vector<cd64>> acc_;
  std::map<int, std::mt19937_64> rng_;
  std::map<int, std::unique_ptr<SigMFWriter>> out_;
  std::map<std::pair<double, double>, std::unique_ptr<PolyphaseInterpolator>> interp_;
  int maxTaps_ = 0;
  bool havePending_ = false;
  Window pending_;
  std::ostream* logPL_ = nullptr;
  std::ostream* logPD_ = nullptr;
  double nextLogT_ = 0.0;
  std::map<std::string, bool> warned_;
};

}  // namespace et

#include "et/ChannelEngine.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace et {

namespace {
Vec3 toBody(const Vec3& v, double yaw) {  // world -> body (yaw only)
  const double c = std::cos(yaw), s = std::sin(yaw);
  return {c * v.x + s * v.y, -s * v.x + c * v.y, v.z};
}
double wrappedPhaseDeg(double fHz, double distM) {  // -360 f d / c degrees, wrapped to [-180, 180]
  const double cyc = fHz * distM / kC;
  return -360.0 * (cyc - std::round(cyc));
}
}  // namespace

void ChannelEngine::SetLogs(std::ostream* pathLoss, std::ostream* phaseDoppler) {
  logPL_ = pathLoss;
  logPD_ = phaseDoppler;
  if (logPL_) *logPL_ << "time_s,link,kind,tx,target,rx,distance_m,path_loss_db,rcs_dbsm,rx_power_dbm,tx_gain_dbi,rx_gain_dbi\n";
  if (logPD_) *logPD_ << "time_s,link,kind,tx,target,rx,distance_m,phase_deg,doppler_hz\n";
}

const PolyphaseInterpolator& ChannelEngine::interpolator(double fsTx, double fsRx) {
  auto& p = interp_[{fsTx, fsRx}];
  if (!p) {
    const double ratio = fsTx / fsRx;  // > 1: receiver decimates -> anti-alias at its Nyquist
    int taps = s_.interpTaps;
    double cutoff = 0.5;
    if (ratio > 1.0) {
      taps = int(std::ceil(s_.interpTaps * ratio));
      taps += taps % 2;
      cutoff = 0.5 / ratio;
    }
    p = std::make_unique<PolyphaseInterpolator>(taps, 1024, cutoff);
    maxTaps_ = std::max(maxTaps_, taps);
  }
  return *p;
}

int ChannelEngine::lookaheadSamples(double fsTx, double fsRx) { return interpolator(fsTx, fsRx).numTaps() / 2 + 1; }

// ------------------------------------------------------------------ per-link geometry
ChannelEngine::LinkGeom ChannelEngine::directGeom(const NodeInfo& tx, const NodeInfo& rx, const NodeState& sTx,
                                                  const NodeState& sRx) const {
  LinkGeom g;
  g.fHz = tx.txFreqHz;
  Vec3 pTx = sTx.pos;
  if (s_.lightTimeCorrection) pTx = pTx - sTx.vel * (norm(sRx.pos - pTx) / kC);  // position at emission
  const Vec3 d = sRx.pos - pTx;
  g.hop[0].R = norm(d);
  g.hop[0].rate = dot(normalized(d), sRx.vel - sTx.vel);
  g.hop[0].lossDb = s_.pathLoss.lossDb(g.hop[0].R, g.fHz);
  g.totalLossDb = g.hop[0].lossDb;
  const Vec3 u = normalized(d);
  g.txGainDb = tx.txAntenna.gainDbi(u);   // tx -> rx
  g.rxGainDb = rx.rxAntenna.gainDbi(-u);  // rx -> tx
  g.amp = std::sqrt(dbmToW(tx.txPowerDbm + g.txGainDb + g.rxGainDb - g.totalLossDb));
  return g;
}

ChannelEngine::LinkGeom ChannelEngine::echoGeom(const NodeInfo& tx, const NodeInfo& tg, const NodeInfo& rx,
                                                const NodeState& sTx, const NodeState& sTg,
                                                const NodeState& sRx) const {
  LinkGeom g;
  g.nHops = 2;
  g.fHz = tx.txFreqHz;
  Vec3 pTg = sTg.pos, pTx = sTx.pos;
  if (s_.lightTimeCorrection) {  // target at reflection time, transmitter at emission time
    const double dt2 = norm(sRx.pos - pTg) / kC;
    pTg = pTg - sTg.vel * dt2;
    pTx = pTx - sTx.vel * dt2;
    pTx = pTx - sTx.vel * (norm(pTg - pTx) / kC);
  }
  const Vec3 d1 = pTg - pTx, d2 = sRx.pos - pTg;
  const Vec3 u1 = normalized(d1), u2 = normalized(d2);
  g.hop[0].R = norm(d1);
  g.hop[1].R = norm(d2);
  g.hop[0].rate = dot(u1, sTg.vel - sTx.vel);
  g.hop[1].rate = dot(u2, sRx.vel - sTg.vel);
  g.hop[0].lossDb = s_.pathLoss.lossDb(g.hop[0].R, g.fHz);
  g.hop[1].lossDb = s_.pathLoss.lossDb(g.hop[1].R, g.fHz);
  const double lambda = kC / g.fHz;
  g.rcsM2 = tg.rcs->sigmaM2(toBody(-u1, sTg.yawRad), toBody(u2, sTg.yawRad));
  g.reflGainDb = 10.0 * std::log10(std::max(4.0 * kPi * g.rcsM2 / (lambda * lambda), 1e-30));
  g.totalLossDb = g.hop[0].lossDb + g.hop[1].lossDb - g.reflGainDb;
  g.txGainDb = tx.txAntenna.gainDbi(u1);   // tx -> target
  g.rxGainDb = rx.rxAntenna.gainDbi(-u2);  // rx -> target
  g.amp = std::sqrt(dbmToW(tx.txPowerDbm + g.txGainDb + g.rxGainDb - g.totalLossDb));
  return g;
}

// ------------------------------------------------------------------ rendering
void ChannelEngine::renderPath(int txIdx, int rxIdx, const LinkGeom& a, const LinkGeom& b, const Window& w,
                               const std::string& label) {
  if (std::max(a.path(), b.path()) / kC > s_.maxPathDelayS) {
    if (!warned_[label]) std::cerr << "warning: " << label << " longer than max_path_delay_s; skipped\n";
    warned_[label] = true;
    return;
  }
  const NodeInfo& tx = (*nodes_)[size_t(txIdx)];
  const NodeInfo& rx = (*nodes_)[size_t(rxIdx)];
  const double fsTx = tx.txRateHz, fsRx = rx.rxRateHz;
  const double dF = tx.txFreqHz - rx.rxFreqHz;  // residual carrier offset after rx down-conversion
  const PolyphaseInterpolator& f = interpolator(fsTx, fsRx);
  const SampleHistory& h = hist_.at(txIdx);
  std::vector<cd64>& acc = acc_.at(rxIdx);
  const size_t N = acc.size();
  const int64_t n0 = std::llround(w.t0 * fsRx);

  // Distance -> delay and carrier phase, linear in time across the step (constant Doppler).
  const double pathA = a.path(), dPath = (b.path() - pathA) / double(N);
  const double cycA = a.fHz * pathA / kC, cycB = b.fHz * b.path() / kC;
  cd64 rot = phasor(-cycA);
  const cd64 rotStep = phasor(-(cycB - cycA) / double(N));
  cd64 lo = phasor(dF * double(n0) / fsRx);
  const cd64 loStep = phasor(dF / fsRx);
  const double dAmp = (b.amp - a.amp) / double(N);
  for (size_t i = 0; i < N; ++i) {
    const double tn = double(n0 + int64_t(i)) / fsRx;
    const double tau = (pathA + dPath * double(i)) / kC;
    const cf32 s = h.interpolate(f, (tn - tau) * fsTx);
    acc[i] += (a.amp + dAmp * double(i)) * rot * lo * cd64(s.real(), s.imag());
    rot *= rotStep;
    lo *= loStep;
  }
}

void ChannelEngine::renderWindow(const Window& w) {
  const auto& nodes = *nodes_;
  for (auto& [rx, acc] : acc_) acc.assign(size_t(std::llround((w.t1 - w.t0) * nodes[size_t(rx)].rxRateHz)), cd64{});

  for (const DirectLink& l : *direct_) {
    const auto& tx = nodes[size_t(l.tx)];
    const auto& rx = nodes[size_t(l.rx)];
    renderPath(l.tx, l.rx, directGeom(tx, rx, w.s0[size_t(l.tx)], w.s0[size_t(l.rx)]),
               directGeom(tx, rx, w.s1[size_t(l.tx)], w.s1[size_t(l.rx)]), w, tx.name + "->" + rx.name);
  }
  for (const EchoLink& l : *echo_) {
    const auto& tx = nodes[size_t(l.tx)];
    const auto& tg = nodes[size_t(l.target)];
    const auto& rx = nodes[size_t(l.rx)];
    renderPath(l.tx, l.rx, echoGeom(tx, tg, rx, w.s0[size_t(l.tx)], w.s0[size_t(l.target)], w.s0[size_t(l.rx)]),
               echoGeom(tx, tg, rx, w.s1[size_t(l.tx)], w.s1[size_t(l.target)], w.s1[size_t(l.rx)]), w,
               tx.name + "->" + tg.name + "->" + rx.name);
  }

  // Coherent sum is complete: add thermal noise and write each receiver's I/Q.
  for (auto& [rx, acc] : acc_) {
    const NodeInfo& n = nodes[size_t(rx)];
    const double sigma =
        s_.noise ? std::sqrt(kBoltzmann * s_.noiseTemperatureK * dbToLin(n.rxNoiseFigureDb) * n.rxRateHz / 2.0) : 0.0;
    std::normal_distribution<double> nd(0.0, 1.0);
    auto& rng = rng_[rx];
    std::vector<cf32> out(acc.size());
    for (size_t i = 0; i < acc.size(); ++i) {
      cd64 v = acc[i];
      if (sigma > 0.0) v += cd64(sigma * nd(rng), sigma * nd(rng));
      out[i] = {float(v.real()), float(v.imag())};
    }
    if (auto it = out_.find(rx); it != out_.end()) it->second->write(out);
  }
  if (logPL_ || logPD_) logWindow(w);

  // Keep tx history for the longest allowed path into the next window.
  for (auto& [tx, h] : hist_) {
    const double fs = nodes[size_t(tx)].txRateHz;
    h.discardBefore(int64_t(std::floor((w.t1 - s_.maxPathDelayS) * fs)) - maxTaps_ - 2);
  }
}

void ChannelEngine::ProcessStep(const StepInput& in) {
  nodes_ = in.nodes;
  direct_ = in.directLinks;
  echo_ = in.echoLinks;
  if (acc_.empty()) {  // first step: set up receivers
    for (const NodeInfo& n : *nodes_)
      if (n.hasRx) {
        acc_[n.index];
        rng_[n.index].seed(splitmix64(s_.seed ^ (0x5EEDull + uint64_t(n.index))));
      }
    for (const DirectLink& l : *direct_) interpolator((*nodes_)[size_t(l.tx)].txRateHz, (*nodes_)[size_t(l.rx)].rxRateHz);
    for (const EchoLink& l : *echo_) interpolator((*nodes_)[size_t(l.tx)].txRateHz, (*nodes_)[size_t(l.rx)].rxRateHz);
  }
  for (const auto& [tx, iq] : in.txIq) {
    const size_t expect = size_t(std::llround((in.t1 - in.t0) * (*nodes_)[size_t(tx)].txRateHz));
    if (iq.size() != expect) throw std::runtime_error("ProcessStep: tx block has wrong length");
    if (size_t(maxTaps_ / 2 + 1) > iq.size()) throw std::runtime_error("step too short for the interpolator look-ahead");
    hist_[tx].append(iq.data(), iq.size());
  }
  if (havePending_) renderWindow(pending_);
  pending_ = {in.t0, in.t1, in.statesAtT0, in.statesAtT1};
  havePending_ = true;
}

void ChannelEngine::Flush() {
  if (!havePending_) return;
  for (auto& [tx, h] : hist_) {  // silence after the end of the run provides the look-ahead
    const std::vector<cf32> z(size_t(std::llround((pending_.t1 - pending_.t0) * (*nodes_)[size_t(tx)].txRateHz)));
    h.append(z.data(), z.size());
  }
  renderWindow(pending_);
  havePending_ = false;
}

// ------------------------------------------------------------------ logging
void ChannelEngine::logWindow(const Window& w) {
  if (w.t0 + 1e-12 < nextLogT_) return;
  nextLogT_ = s_.logIntervalS > 0.0 ? w.t0 + s_.logIntervalS : w.t1;
  const auto& nodes = *nodes_;
  auto put = [&](std::ostream* os, const std::string& link, const char* kind, const std::string& tx,
                 const std::string& tg, const std::string& rx) -> std::ostream& {
    *os << std::setprecision(10) << w.t0 << ',' << link << ',' << kind << ',' << tx << ',' << tg << ',' << rx << ',';
    return *os;
  };
  for (const DirectLink& l : *direct_) {
    const auto& tx = nodes[size_t(l.tx)];
    const auto& rx = nodes[size_t(l.rx)];
    const LinkGeom g = directGeom(tx, rx, w.s0[size_t(l.tx)], w.s0[size_t(l.rx)]);
    const std::string link = tx.name + "->" + rx.name;
    const double pr = tx.txPowerDbm + g.txGainDb + g.rxGainDb - g.totalLossDb;
    if (logPL_)
      put(logPL_, link, "direct", tx.name, "", rx.name) << g.hop[0].R << ',' << g.hop[0].lossDb << ",," << pr << ','
                                                        << g.txGainDb << ',' << g.rxGainDb << '\n';
    if (logPD_)
      put(logPD_, link, "direct", tx.name, "", rx.name)
          << g.hop[0].R << ',' << wrappedPhaseDeg(g.fHz, g.hop[0].R) << ',' << -g.fHz * g.hop[0].rate / kC << '\n';
  }
  for (const EchoLink& l : *echo_) {
    const auto& tx = nodes[size_t(l.tx)];
    const auto& tg = nodes[size_t(l.target)];
    const auto& rx = nodes[size_t(l.rx)];
    const LinkGeom g = echoGeom(tx, tg, rx, w.s0[size_t(l.tx)], w.s0[size_t(l.target)], w.s0[size_t(l.rx)]);
    const std::string link = tx.name + "->" + tg.name + "->" + rx.name;
    const double fd1 = -g.fHz * g.hop[0].rate / kC, fd2 = -g.fHz * g.hop[1].rate / kC;
    if (logPL_) {
      put(logPL_, link, "hop_tx_target", tx.name, tg.name, rx.name)
          << g.hop[0].R << ',' << g.hop[0].lossDb << ",,," << g.txGainDb << ",\n";
      put(logPL_, link, "hop_target_rx", tx.name, tg.name, rx.name)
          << g.hop[1].R << ',' << g.hop[1].lossDb << ",,,," << g.rxGainDb << '\n';
      put(logPL_, link, "echo_total", tx.name, tg.name, rx.name)
          << g.path() << ',' << g.totalLossDb << ',' << linToDb(g.rcsM2) << ','
          << tx.txPowerDbm + g.txGainDb + g.rxGainDb - g.totalLossDb << ',' << g.txGainDb << ',' << g.rxGainDb << '\n';
    }
    if (logPD_) {
      put(logPD_, link, "hop_tx_target", tx.name, tg.name, rx.name)
          << g.hop[0].R << ',' << wrappedPhaseDeg(g.fHz, g.hop[0].R) << ',' << fd1 << '\n';
      put(logPD_, link, "hop_target_rx", tx.name, tg.name, rx.name)
          << g.hop[1].R << ',' << wrappedPhaseDeg(g.fHz, g.hop[1].R) << ',' << fd2 << '\n';
      put(logPD_, link, "echo_total", tx.name, tg.name, rx.name)
          << g.path() << ',' << wrappedPhaseDeg(g.fHz, g.path()) << ',' << fd1 + fd2 << '\n';
    }
  }
}

}  // namespace et

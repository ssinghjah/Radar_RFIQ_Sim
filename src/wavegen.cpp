// et_wavegen: writes radar transmit waveforms as SigMF recordings (cf32_le, unit magnitude while
// transmitting, so the node's power_dbm is the peak power).
//   et_wavegen lfm   --fs 4e6 --fc 3.5e9 --bw 3.2e6 --pw 10e-6 --pri 100e-6 --n 1000 -o lfm
//   et_wavegen pulse --fs 4e6 --fc 3.5e9 --pw 1e-6 --pri 100e-6 --n 1000 -o pulse
//   et_wavegen fmcw  --fs 4e6 --fc 3.5e9 --bw 3e6 --tc 50e-6 [--idle 10e-6] --n 256 -o fmcw
//   et_wavegen cw    --fs 1e6 --fc 3.5e9 --dur 0.1 -o cw
#include <iostream>
#include <map>
#include <sstream>

#include "et/SigMF.h"

using namespace et;

namespace {
void chirp(std::vector<cf32>& v, double fs, double bw, size_t n) {  // up-chirp -bw/2 .. +bw/2
  const double T = double(n) / fs;
  for (size_t i = 0; i < n; ++i) {
    const double t = double(i) / fs;
    const cd64 p = phasor(0.5 * (bw / T) * t * t - 0.5 * bw * t);
    v.emplace_back(float(p.real()), float(p.imag()));
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: et_wavegen <lfm|pulse|fmcw|cw> --fs Hz --fc Hz [...] -o base\n";
    return 2;
  }
  const std::string kind = argv[1];
  std::map<std::string, double> a;
  std::string out;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "-o") out = argv[i + 1];
    else a[k.substr(2)] = std::stod(argv[i + 1]);
  }
  try {
    auto need = [&](const char* k) {
      if (!a.count(k)) throw std::runtime_error(std::string("missing --") + k);
      return a[k];
    };
    if (out.empty()) throw std::runtime_error("missing -o");
    const double fs = need("fs");
    auto ns = [&](double s) { return size_t(std::llround(s * fs)); };
    std::vector<cf32> v;
    std::ostringstream desc;
    if (kind == "lfm" || kind == "pulse") {
      const size_t npw = ns(need("pw")), npri = ns(need("pri"));
      if (npw == 0 || npw > npri) throw std::runtime_error("need 0 < pw <= pri");
      for (int p = 0; p < int(need("n")); ++p) {
        if (kind == "lfm") chirp(v, fs, need("bw"), npw);
        else v.insert(v.end(), npw, cf32(1.0f, 0.0f));
        v.insert(v.end(), npri - npw, cf32{});
      }
      desc << kind << " pulse train: pw " << a["pw"] << " s, pri " << a["pri"] << " s" << (kind == "lfm" ? ", bw " : "")
           << (kind == "lfm" ? std::to_string(a["bw"]) + " Hz" : "");
    } else if (kind == "fmcw") {
      for (int c = 0; c < int(need("n")); ++c) {
        chirp(v, fs, need("bw"), ns(need("tc")));
        v.insert(v.end(), ns(a.count("idle") ? a["idle"] : 0.0), cf32{});
      }
      desc << "fmcw: tc " << a["tc"] << " s, bw " << a["bw"] << " Hz";
    } else if (kind == "cw") {
      v.assign(ns(need("dur")), cf32(1.0f, 0.0f));
      desc << "cw";
    } else {
      throw std::runtime_error("unknown waveform " + kind);
    }
    SigMFWriter w(out, fs, a.count("fc") ? a["fc"] : 0.0, desc.str());
    w.write(v);
    std::cout << "wrote " << w.dataPath() << " (" << v.size() << " samples at " << fs << " Hz): " << desc.str() << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}

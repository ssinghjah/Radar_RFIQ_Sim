#include "et/SigMF.h"

#include <cstring>
#include <stdexcept>

#include "et/Json.h"

namespace et {

namespace {
std::string stripExt(const std::string& p) {
  for (const char* ext : {".sigmf-meta", ".sigmf-data"}) {
    const size_t n = std::strlen(ext);
    if (p.size() > n && p.compare(p.size() - n, n, ext) == 0) return p.substr(0, p.size() - n);
  }
  return p;
}
size_t bytesPer(const std::string& dt) {
  if (dt == "cf32_le") return 8;
  if (dt == "ci16_le") return 4;
  if (dt == "ci8") return 2;
  throw std::runtime_error("SigMF datatype '" + dt + "' not supported (cf32_le, ci16_le, ci8)");
}
}  // namespace

SigMFInfo readSigMFInfo(const std::string& path) {
  SigMFInfo in;
  const std::string base = stripExt(path);
  in.metaPath = base + ".sigmf-meta";
  in.dataPath = base + ".sigmf-data";
  const Json meta = Json::parseFile(in.metaPath);
  const Json& g = meta["global"];
  in.datatype = g["core:datatype"].str();
  in.sampleRateHz = g.num("core:sample_rate", 0.0);
  if (meta.has("captures") && meta["captures"].size() > 0) in.frequencyHz = meta["captures"].at(0).num("core:frequency", 0.0);
  std::ifstream f(in.dataPath, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + in.dataPath);
  in.numSamples = size_t(f.tellg()) / bytesPer(in.datatype);
  if (in.numSamples == 0) throw std::runtime_error(in.dataPath + " is empty");
  return in;
}

SigMFReader::SigMFReader(const std::string& path, bool loop) : info_(readSigMFInfo(path)), loop_(loop) {
  f_.open(info_.dataPath, std::ios::binary);
  bytesPerSample_ = bytesPer(info_.datatype);
}

void SigMFReader::read(cf32* dst, size_t n) {
  size_t got = 0;
  raw_.resize(n * bytesPerSample_);
  while (got < n) {
    if (eof_) {
      std::fill(dst + got, dst + n, cf32{});
      return;
    }
    f_.read(raw_.data(), std::streamsize((n - got) * bytesPerSample_));
    const size_t k = size_t(f_.gcount()) / bytesPerSample_;
    for (size_t i = 0; i < k; ++i) {
      const char* r = raw_.data() + i * bytesPerSample_;
      if (bytesPerSample_ == 8) {
        std::memcpy(&dst[got + i], r, 8);
      } else if (bytesPerSample_ == 4) {
        int16_t iq[2];
        std::memcpy(iq, r, 4);
        dst[got + i] = {iq[0] / 32768.0f, iq[1] / 32768.0f};
      } else {
        dst[got + i] = {int8_t(r[0]) / 128.0f, int8_t(r[1]) / 128.0f};
      }
    }
    got += k;
    if (got < n) {
      f_.clear();
      if (loop_) f_.seekg(0);
      else eof_ = true;
    }
  }
}

SigMFWriter::SigMFWriter(const std::string& basePath, double sampleRateHz, double frequencyHz, std::string description)
    : base_(stripExt(basePath)), dataPath_(base_ + ".sigmf-data"), description_(std::move(description)),
      fs_(sampleRateHz), fc_(frequencyHz), f_(dataPath_, std::ios::binary) {
  if (!f_) throw std::runtime_error("cannot create " + dataPath_);
}

void SigMFWriter::write(const std::vector<cf32>& s) {
  f_.write(reinterpret_cast<const char*>(s.data()), std::streamsize(s.size() * sizeof(cf32)));
  n_ += s.size();
}

SigMFWriter::~SigMFWriter() {
  f_.close();
  std::ofstream m(base_ + ".sigmf-meta");
  m.precision(15);
  m << "{\n  \"global\": {\n"
    << "    \"core:datatype\": \"cf32_le\",\n"
    << "    \"core:sample_rate\": " << fs_ << ",\n"
    << "    \"core:version\": \"1.0.0\",\n"
    << "    \"core:recorder\": \"echo_twin\",\n"
    << "    \"core:description\": " << Json::quote(description_) << "\n  },\n"
    << "  \"captures\": [ { \"core:sample_start\": 0, \"core:frequency\": " << fc_ << " } ],\n"
    << "  \"annotations\": []\n}\n";
}

}  // namespace et

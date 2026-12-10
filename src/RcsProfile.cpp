#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "et/Propagation.h"

namespace et {

// ------------------------------------------------------------------ AzElTable
std::shared_ptr<AzElTable> AzElTable::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open table " + path);
  std::map<std::pair<double, double>, double> cells;  // (el, az) -> dB, sorted el-major
  std::string line;
  while (std::getline(f, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    for (char& c : line)
      if (c == ',' || c == ';' || c == '\t') c = ' ';
    std::istringstream ss(line);
    double az, el, v;
    if (ss >> az >> el >> v) cells[{el, az}] = v;
  }
  if (cells.empty()) throw std::runtime_error(path + ": no 'az_deg, el_deg, value_db' rows");
  auto t = std::make_shared<AzElTable>();
  t->path_ = path;
  for (const auto& kv : cells) {
    if (t->el_.empty() || t->el_.back() != kv.first.first) t->el_.push_back(kv.first.first);
    if (std::find(t->az_.begin(), t->az_.end(), kv.first.second) == t->az_.end()) t->az_.push_back(kv.first.second);
    t->val_.push_back(kv.second);
  }
  std::sort(t->az_.begin(), t->az_.end());
  if (t->val_.size() != t->az_.size() * t->el_.size())
    throw std::runtime_error(path + ": rows do not form a complete regular az/el grid");
  return t;
}

double AzElTable::valueDb(double azDeg, double elDeg) const {
  size_t i0 = 0, i1 = 0, j0 = 0, j1 = 0;
  double wa = 0.0, we = 0.0;
  if (az_.size() > 1) {  // periodic azimuth
    const double a0 = az_.front();
    double q = std::fmod(azDeg - a0, 360.0);
    if (q < 0.0) q += 360.0;
    q += a0;
    if (q >= az_.back()) {
      i0 = az_.size() - 1;
      const double span = a0 + 360.0 - az_.back();
      wa = span > 1e-12 ? (q - az_.back()) / span : 0.0;
    } else {
      i1 = size_t(std::upper_bound(az_.begin(), az_.end(), q) - az_.begin());
      i0 = i1 - 1;
      wa = (q - az_[i0]) / (az_[i1] - az_[i0]);
    }
  }
  if (el_.size() > 1) {  // clamped elevation
    const double e = std::clamp(elDeg, el_.front(), el_.back());
    j1 = std::min(size_t(std::upper_bound(el_.begin(), el_.end(), e) - el_.begin()), el_.size() - 1);
    j0 = j1 - 1;
    we = (e - el_[j0]) / (el_[j1] - el_[j0]);
  }
  auto v = [&](size_t j, size_t i) { return val_[j * az_.size() + i]; };
  return (1 - we) * ((1 - wa) * v(j0, i0) + wa * v(j0, i1)) + we * ((1 - wa) * v(j1, i0) + wa * v(j1, i1));
}

double AzElTable::maxDb() const { return *std::max_element(val_.begin(), val_.end()); }

std::string AzElTable::describe() const {
  std::ostringstream s;
  if (constant()) s << "constant " << val_[0] << " dB";
  else s << az_.size() << " az x " << el_.size() << " el table, max " << maxDb() << " dB";
  return s.str() + " (" + path_ + ")";
}

// ------------------------------------------------------------------ RcsProfile
std::shared_ptr<RcsProfile> RcsProfile::load(const std::string& path) {
  auto p = std::make_shared<RcsProfile>();
  p->table_ = AzElTable::load(path);
  return p;
}

double RcsProfile::sigmaM2(const Vec3& toTxBody, const Vec3& toRxBody) const {
  if (table_->constant()) return dbToLin(table_->valueDb(0, 0));
  Vec3 b = toTxBody + toRxBody;
  b = norm(b) < 1e-9 ? toTxBody : normalized(b);  // exact forward scatter: bisector undefined
  return dbToLin(table_->valueDb(rad2deg(std::atan2(b.y, b.x)), rad2deg(std::asin(std::clamp(b.z, -1.0, 1.0)))));
}

// ------------------------------------------------------------------ Antenna
Antenna Antenna::isotropic(double gainDbi) {
  Antenna a;
  a.isoDbi_ = gainDbi;
  return a;
}

Antenna Antenna::fromPattern(const std::string& path, double bearingDeg, double tiltDeg) {
  Antenna a;
  a.pattern_ = AzElTable::load(path);
  a.bearingDeg_ = bearingDeg;
  a.tiltDeg_ = tiltDeg;
  // Antenna frame: x = boresight, y = left, z = up. ENU azimuth (CCW from East) = 90 - bearing.
  a.worldToAntenna_ = bodyToWorldRotation(deg2rad(90.0 - bearingDeg), deg2rad(tiltDeg), 0.0).transposed();
  return a;
}

double Antenna::gainDbi(const Vec3& dirWorld) const {
  if (!pattern_) return isoDbi_;
  const Vec3 d = worldToAntenna_ * dirWorld;
  return pattern_->valueDb(rad2deg(std::atan2(d.y, d.x)), rad2deg(std::asin(std::clamp(d.z, -1.0, 1.0))));
}

std::string Antenna::describe() const {
  std::ostringstream s;
  if (!pattern_) s << "isotropic " << isoDbi_ << " dBi";
  else s << "pattern " << pattern_->describe() << ", bearing " << bearingDeg_ << " deg, tilt " << tiltDeg_ << " deg";
  return s.str();
}

}  // namespace et

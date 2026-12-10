#include "et/Json.h"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace et {

class JsonParser {
 public:
  JsonParser(const std::string& s, const std::string& src) : s_(s), src_(src) {}

  Json parseDocument() {
    Json v = value();
    ws();
    if (i_ != s_.size()) fail("trailing characters");
    return v;
  }

 private:
  [[noreturn]] void fail(const std::string& what) const {
    size_t line = 1;
    for (size_t k = 0; k < i_ && k < s_.size(); ++k) line += (s_[k] == '\n');
    throw std::runtime_error(src_ + ":" + std::to_string(line) + ": JSON " + what);
  }
  void ws() {
    for (;;) {
      while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
      if (i_ + 1 < s_.size() && s_[i_] == '/' && s_[i_ + 1] == '/') {  // line comment
        while (i_ < s_.size() && s_[i_] != '\n') ++i_;
        continue;
      }
      return;
    }
  }
  bool consume(char c) {
    ws();
    if (i_ < s_.size() && s_[i_] == c) {
      ++i_;
      return true;
    }
    return false;
  }
  void expect(char c) {
    if (!consume(c)) fail(std::string("expected '") + c + "'");
  }
  bool literal(const char* w) {
    const size_t n = std::char_traits<char>::length(w);
    if (s_.compare(i_, n, w) == 0) {
      i_ += n;
      return true;
    }
    return false;
  }
  std::string string() {
    expect('"');
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
      char c = s_[i_++];
      if (c == '\\') {
        if (i_ >= s_.size()) fail("bad escape");
        const char e = s_[i_++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {  // BMP code point -> UTF-8
            if (i_ + 4 > s_.size()) fail("bad \\u escape");
            const unsigned cp = unsigned(std::strtoul(s_.substr(i_, 4).c_str(), nullptr, 16));
            i_ += 4;
            if (cp < 0x80) out += char(cp);
            else if (cp < 0x800) out += char(0xC0 | (cp >> 6)), out += char(0x80 | (cp & 0x3F));
            else out += char(0xE0 | (cp >> 12)), out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
            break;
          }
          default: fail("bad escape");
        }
      } else {
        out += c;
      }
    }
    if (i_ >= s_.size()) fail("unterminated string");
    ++i_;
    return out;
  }
  Json value() {
    ws();
    if (i_ >= s_.size()) fail("unexpected end of input");
    Json v;
    const char c = s_[i_];
    if (c == '{') {
      ++i_;
      v.t_ = Json::Type::Object;
      if (consume('}')) return v;
      do {
        ws();
        v.keys_.push_back(string());
        expect(':');
        v.vals_.push_back(value());
      } while (consume(','));
      expect('}');
    } else if (c == '[') {
      ++i_;
      v.t_ = Json::Type::Array;
      if (consume(']')) return v;
      do v.vals_.push_back(value());
      while (consume(','));
      expect(']');
    } else if (c == '"') {
      v.t_ = Json::Type::String;
      v.s_ = string();
    } else if (literal("true")) {
      v.t_ = Json::Type::Bool;
      v.b_ = true;
    } else if (literal("false")) {
      v.t_ = Json::Type::Bool;
    } else if (literal("null")) {
      v.t_ = Json::Type::Null;
    } else {
      const char* begin = s_.c_str() + i_;
      char* end = nullptr;
      v.n_ = std::strtod(begin, &end);
      if (end == begin) fail("unexpected character");
      v.t_ = Json::Type::Number;
      i_ += size_t(end - begin);
    }
    return v;
  }

  const std::string& s_;
  std::string src_;
  size_t i_ = 0;
};

Json Json::parse(const std::string& text, const std::string& source) { return JsonParser(text, source).parseDocument(); }

Json Json::parseFile(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str(), path);
}

bool Json::has(const std::string& key) const {
  if (t_ != Type::Object) return false;
  for (const auto& k : keys_)
    if (k == key) return true;
  return false;
}

const Json& Json::operator[](const std::string& key) const {
  if (t_ != Type::Object) throw std::runtime_error("JSON: not an object (looking up '" + key + "')");
  for (size_t i = 0; i < keys_.size(); ++i)
    if (keys_[i] == key) return vals_[i];
  throw std::runtime_error("JSON: missing key '" + key + "'");
}

const Json& Json::at(size_t i) const {
  if (t_ != Type::Array || i >= vals_.size()) throw std::runtime_error("JSON: array index out of range");
  return vals_[i];
}

double Json::num() const {
  if (t_ != Type::Number) throw std::runtime_error("JSON: expected a number");
  return n_;
}
const std::string& Json::str() const {
  if (t_ != Type::String) throw std::runtime_error("JSON: expected a string");
  return s_;
}
bool Json::boolean() const {
  if (t_ != Type::Bool) throw std::runtime_error("JSON: expected true/false");
  return b_;
}
double Json::num(const std::string& key, double def) const { return has(key) && !(*this)[key].isNull() ? (*this)[key].num() : def; }
std::string Json::str(const std::string& key, const std::string& def) const {
  return has(key) && !(*this)[key].isNull() ? (*this)[key].str() : def;
}
bool Json::boolean(const std::string& key, bool def) const { return has(key) ? (*this)[key].boolean() : def; }

std::string Json::quote(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o + "\"";
}

}  // namespace et

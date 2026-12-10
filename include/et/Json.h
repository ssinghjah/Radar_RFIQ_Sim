#pragma once
// Minimal JSON reader/writer for config files and SigMF metadata. Accepts standard JSON plus
// "//" line comments (convenient in hand-written configs).
#include <string>
#include <vector>

namespace et {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  static Json parse(const std::string& text, const std::string& source = "<string>");
  static Json parseFile(const std::string& path);

  Type type() const { return t_; }
  bool isNull() const { return t_ == Type::Null; }
  bool isNumber() const { return t_ == Type::Number; }
  bool isString() const { return t_ == Type::String; }
  bool isObject() const { return t_ == Type::Object; }
  bool isArray() const { return t_ == Type::Array; }

  // Object access.
  bool has(const std::string& key) const;
  const Json& operator[](const std::string& key) const;  // throws if missing
  const std::vector<std::string>& keys() const { return keys_; }
  double num(const std::string& key, double def) const;
  std::string str(const std::string& key, const std::string& def) const;
  bool boolean(const std::string& key, bool def) const;

  // Array access.
  size_t size() const { return vals_.size(); }
  const Json& at(size_t i) const;

  // Scalars (throw on type mismatch).
  double num() const;
  const std::string& str() const;
  bool boolean() const;

  static std::string quote(const std::string& s);  // JSON string literal

 private:
  friend class JsonParser;
  Type t_ = Type::Null;
  bool b_ = false;
  double n_ = 0.0;
  std::string s_;
  std::vector<std::string> keys_;  // object keys (parallel to vals_)
  std::vector<Json> vals_;         // object values or array elements
};

}  // namespace et

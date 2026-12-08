/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

/*
 * The arithmetic simplification module takes reference from:
 * - Apache TVM (https://github.com/apache/tvm), Apache License 2.0
 * - MLC-Python (https://github.com/mlc-ai/mlc-python), Apache License 2.0
 */

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>

#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/arith/int_operator.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/functor.h"

namespace pypto {
namespace ir {
namespace arith {

// ============================================================================
// Internal Entry type with normalization
// ============================================================================

/// Internal representation: value = coeff * k + base.
/// coeff >= 0; when coeff > 0, base is normalized to [0, coeff).
struct Entry {
  int64_t coeff{1};
  int64_t base{0};

  Entry() = default;

  Entry(int64_t c, int64_t b) : coeff(c), base(b) {
    INTERNAL_CHECK(c >= 0) << "Modular coefficient must be nonnegative";
    if (c != 0) base = floormod(b, c);
  }

  [[nodiscard]] bool is_const() const { return coeff == 0; }
};

/// No useful modular info.
static Entry Everything() { return {1, 0}; }

static Entry CheckedEntry(uint64_t coeff, __int128 base) {
  if (coeff > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      base < std::numeric_limits<int64_t>::min() || base > std::numeric_limits<int64_t>::max()) {
    return Everything();
  }
  return {static_cast<int64_t>(coeff), static_cast<int64_t>(base)};
}

/// Union of two modular sets: values that could come from either set.
static Entry Union(const Entry& a, const Entry& b) {
  // {a.coeff * x + a.base} ∪ {b.coeff * y + b.base}
  //   => {gcd(a.coeff, b.coeff) * z + base}
  int64_t coeff = ZeroAwareGCD(a.coeff, b.coeff);
  if (coeff == 0) {
    if (a.base == b.base) return a;
    return Everything();
  }
  // Reduce both representatives to the nonnegative interval before taking
  // their difference. Opposite-signed remainders may differ by over int64.
  const auto base0 = floormod(a.base, coeff);
  const auto base1 = floormod(b.base, coeff);
  if (base0 == base1) {
    return {coeff, base0};
  }
  // Fallback: use gcd(coeff, |base0 - base1|) to capture patterns like
  // {4k+1} ∪ {4k+3} = {2k+1} (odd numbers).
  return {ZeroAwareGCD(coeff, std::abs(base0 - base1)), base0};
}

/// Intersection of two modular sets using the Chinese Remainder Theorem.
static Entry Intersect(const Entry& a, const Entry& b) {
  const __int128 difference = __int128(b.base) - a.base;
  if (a.is_const() && b.is_const()) return difference == 0 ? a : Everything();
  if (a.is_const()) return difference % b.coeff == 0 ? a : Everything();
  if (b.is_const()) return difference % a.coeff == 0 ? b : Everything();

  int64_t x, y;
  const auto gcd = ExtendedEuclidean(a.coeff, b.coeff, &x, &y);
  if (difference % gcd != 0) return Everything();
  const auto reduced_period = b.coeff / gcd;
  const __int128 period = __int128(a.coeff) * reduced_period;
  if (period > std::numeric_limits<int64_t>::max()) {
    // A wrapped period would exclude solutions. The analyzer can represent
    // the whole integer set when the intersection cannot fit in an Entry.
    return Everything();
  }
  // Normalize the multiplier before applying it to a.coeff. This bounds the
  // representative below the checked period even for large Bezout products.
  __int128 multiplier = (difference / gcd * x) % reduced_period;
  if (multiplier < 0) multiplier += reduced_period;
  const auto base = multiplier * a.coeff + a.base;
  return {static_cast<int64_t>(period), static_cast<int64_t>(base)};
}

// ============================================================================
// Implementation class — extends ExprFunctor<Entry>
// ============================================================================

class ModularSetAnalyzer::Impl : public ExprFunctor<Entry> {
 public:
  explicit Impl(Analyzer* parent) : parent_(parent) {}

  void Update(const VarPtr& var, const Entry& entry) { var_map_[var.get()] = entry; }

  void Unbind(const VarPtr& var) { var_map_.erase(var.get()); }

  std::function<void()> EnterConstraint(const ExprPtr& constraint);

  Entry VisitExpr(const ExprPtr& expr) override { return ExprFunctor<Entry>::VisitExpr(expr); }

 protected:
  // --- Leaf nodes ---

  Entry VisitExpr_(const ConstIntPtr& op) override { return {0, op->value_}; }

  Entry VisitExpr_(const ConstFloatPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const ConstBoolPtr& op) override { return {0, op->value_ ? 1 : 0}; }

  Entry VisitExpr_(const VarPtr& op) override {
    auto it = var_map_.find(op.get());
    if (it != var_map_.end()) return it->second;
    return Everything();
  }

  Entry VisitExpr_(const IterArgPtr& op) override {
    auto it = var_map_.find(op.get());
    if (it != var_map_.end()) return it->second;
    return Everything();
  }

  Entry VisitExpr_(const MemRefPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const WindowBufferPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const CallPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const SubmitPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const MakeTuplePtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const TupleGetItemExprPtr& /*op*/) override { return Everything(); }

  // --- Binary arithmetic ---

  Entry VisitExpr_(const AddPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AddWouldOverflow(a.base, b.base)) return Everything();
    return {ZeroAwareGCD(a.coeff, b.coeff), a.base + b.base};
  }

  Entry VisitExpr_(const SubPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (SubWouldOverflow(a.base, b.base)) return Everything();
    return {ZeroAwareGCD(a.coeff, b.coeff), a.base - b.base};
  }

  Entry VisitExpr_(const MulPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    // (p*x + n) * (q*y + m) = pq*xy + pm*x + qn*y + nm
    // coeff = gcd(pq, pm, qn), base = nm
    if (MulWouldOverflow(a.base, b.base)) return Everything();
    if (MulWouldOverflow(a.coeff, b.coeff) || MulWouldOverflow(a.coeff, b.base) ||
        MulWouldOverflow(a.base, b.coeff)) {
      return Everything();
    }
    const auto pq = SafeAbs(a.coeff * b.coeff);
    const auto pm = SafeAbs(a.coeff * b.base);
    const auto qn = SafeAbs(a.base * b.coeff);
    return CheckedEntry(std::gcd(pq, std::gcd(pm, qn)), __int128(a.base) * b.base);
  }

  Entry VisitExpr_(const FloorDivPtr& op) override {
    auto b = VisitExpr(op->right_);
    if (b.is_const() && b.base != 0) {
      return FloorDivByConst(op->left_, b.base);
    }
    return Everything();
  }

  Entry VisitExpr_(const FloorModPtr& op) override {
    auto b = VisitExpr(op->right_);
    if (b.is_const() && b.base != 0) {
      return FloorModByConst(op->left_, b.base);
    }
    return Everything();
  }

  Entry VisitExpr_(const FloatDivPtr& /*op*/) override { return Everything(); }

  Entry VisitExpr_(const MinPtr& op) override { return Union(VisitExpr(op->left_), VisitExpr(op->right_)); }

  Entry VisitExpr_(const MaxPtr& op) override { return Union(VisitExpr(op->left_), VisitExpr(op->right_)); }

  Entry VisitExpr_(const PowPtr& /*op*/) override { return Everything(); }

  // --- Comparisons (boolean result — no useful modular info) ---

  Entry VisitExpr_(const EqPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const NePtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const LtPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const LePtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const GtPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const GePtr& /*op*/) override { return Everything(); }

  // --- Logical ---

  Entry VisitExpr_(const AndPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const OrPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const XorPtr& /*op*/) override { return Everything(); }

  // --- Bitwise ---

  Entry VisitExpr_(const BitAndPtr& op) override {
    // x & (2^k - 1) is equivalent to x % 2^k
    auto b = VisitExpr(op->right_);
    if (b.is_const() && b.base > 0 && b.base < std::numeric_limits<int64_t>::max()) {
      int64_t mask = b.base;
      // Check if mask + 1 is a power of 2
      if ((mask & (mask + 1)) == 0) {
        return FloorModByConst(op->left_, mask + 1);
      }
    }
    return Everything();
  }

  Entry VisitExpr_(const BitOrPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const BitXorPtr& /*op*/) override { return Everything(); }

  Entry VisitExpr_(const BitShiftLeftPtr& op) override {
    // x << k is equivalent to x * 2^k
    auto b = VisitExpr(op->right_);
    if (b.is_const() && b.base >= 0 && b.base < 63) {
      auto a = VisitExpr(op->left_);
      int64_t multiplier = static_cast<int64_t>(1) << b.base;
      if (MulWouldOverflow(a.coeff, multiplier) || MulWouldOverflow(a.base, multiplier)) {
        return Everything();
      }
      return {a.coeff * multiplier, a.base * multiplier};
    }
    return Everything();
  }

  Entry VisitExpr_(const BitShiftRightPtr& op) override {
    // x >> k is equivalent to x // 2^k
    auto b = VisitExpr(op->right_);
    if (b.is_const() && b.base >= 0 && b.base < 63) {
      return FloorDivByConst(op->left_, static_cast<int64_t>(1) << b.base);
    }
    return Everything();
  }

  // --- Unary ---

  Entry VisitExpr_(const NegPtr& op) override {
    auto a = VisitExpr(op->operand_);
    return CheckedEntry(a.coeff, -__int128(a.base));
  }

  Entry VisitExpr_(const AbsPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const NotPtr& /*op*/) override { return Everything(); }
  Entry VisitExpr_(const BitNotPtr& /*op*/) override { return Everything(); }

  Entry VisitExpr_(const CastPtr& op) override {
    const auto source = GetScalarDtype(op->operand_);
    const auto target = GetScalarDtype(op);
    if ((!source.IsInt() && source != DataType::INDEX) || (!target.IsInt() && target != DataType::INDEX)) {
      return Everything();
    }
    const auto source_bits = source == DataType::INDEX ? 64 : source.GetBit();
    const auto target_bits = target == DataType::INDEX ? 64 : target.GetBit();
    if (source_bits <= 0 || source_bits > 64 || target_bits <= 0 || target_bits > 64) {
      return Everything();
    }
    const bool source_signed = source.IsSignedInt() || source == DataType::INDEX;
    const bool target_signed = target.IsSignedInt() || target == DataType::INDEX;
    const auto entry = VisitExpr(op->operand_);
    if (target_bits >= source_bits &&
        (source_signed == target_signed || (target_signed && target_bits > source_bits))) {
      return entry;
    }
    // A narrowing or sign-changing integer cast can change the value by a
    // multiple of its destination modulus. Keep only the common congruence.
    const __int128 modulus = __int128{1} << target_bits;
    if (entry.is_const()) {
      __int128 value = entry.base % modulus;
      if (value < 0) value += modulus;
      if (target_signed && value >= modulus / 2) value -= modulus;
      return CheckedEntry(0, value);
    }
    const auto coeff = static_cast<uint64_t>(entry.coeff);
    const auto low_bit = coeff & (uint64_t{0} - coeff);
    return CheckedEntry(target_bits == 64 ? low_bit : std::gcd(coeff, static_cast<uint64_t>(modulus)),
                        entry.base);
  }

 private:
  Analyzer* parent_;
  std::unordered_map<const Expr*, Entry> var_map_;

  /// Floor division by a known constant.
  Entry FloorDivByConst(const ExprPtr& lhs, int64_t val) {
    Entry a = VisitExpr(lhs);
    INTERNAL_CHECK_SPAN(val != 0, lhs->span_) << "Internal error: division by zero in FloorDivByConst";
    if ((a.base == std::numeric_limits<int64_t>::min() && val == -1) || a.coeff % val != 0) {
      return Everything();
    }
    return {std::abs(a.coeff / val), floordiv(a.base, val)};
  }

  /// Floor mod by a known constant.
  Entry FloorModByConst(const ExprPtr& lhs, int64_t val) {
    Entry a = VisitExpr(lhs);
    INTERNAL_CHECK_SPAN(val != 0, lhs->span_) << "Internal error: modulo by zero in FloorModByConst";
    if (a.is_const()) {
      // The mathematical remainder for -1 is zero even at INT64_MIN.
      return {0, val == -1 ? 0 : floormod(a.base, val)};
    }
    const uint64_t coeff = std::gcd(static_cast<uint64_t>(a.coeff), SafeAbs(val));
    return CheckedEntry(coeff, a.base);
  }

  /// Update a variable by intersecting with a new entry. Returns recovery function.
  std::function<void()> UpdateByIntersect(const Expr* var_ptr, const Entry& entry) {
    auto it = var_map_.find(var_ptr);
    Entry old = (it != var_map_.end()) ? it->second : Everything();
    var_map_[var_ptr] = Intersect(old, entry);
    return [this, old, var_ptr]() {
      if (old.coeff == 1 && old.base == 0) {
        var_map_.erase(var_ptr);
      } else {
        var_map_[var_ptr] = old;
      }
    };
  }
};

// ============================================================================
// EnterConstraint — parse floormod(var, c) == b patterns
// ============================================================================

std::function<void()> ModularSetAnalyzer::Impl::EnterConstraint(const ExprPtr& constraint) {
  // Pattern: floormod(var, c) == b
  if (auto eq = As<Eq>(constraint)) {
    if (auto fmod = As<FloorMod>(eq->left_)) {
      auto var = As<Var>(fmod->left_);
      auto coeff_ci = As<ConstInt>(fmod->right_);
      auto base_ci = As<ConstInt>(eq->right_);
      if (var && coeff_ci && base_ci && coeff_ci->value_ > 0 && base_ci->value_ >= 0 &&
          base_ci->value_ < coeff_ci->value_) {
        return UpdateByIntersect(var.get(), {coeff_ci->value_, base_ci->value_});
      }
    }
    // Pattern: var == const
    auto var_l = As<Var>(eq->left_);
    auto ci_r = As<ConstInt>(eq->right_);
    if (var_l && ci_r) {
      return UpdateByIntersect(var_l.get(), {0, ci_r->value_});
    }
    auto ci_l = As<ConstInt>(eq->left_);
    auto var_r = As<Var>(eq->right_);
    if (ci_l && var_r) {
      return UpdateByIntersect(var_r.get(), {0, ci_l->value_});
    }
  }
  return nullptr;
}

// ============================================================================
// ModularSetAnalyzer — public interface delegation to Impl
// ============================================================================

ModularSetAnalyzer::ModularSetAnalyzer() : impl_(std::make_unique<Impl>(nullptr)) {}

ModularSetAnalyzer::ModularSetAnalyzer(Analyzer* parent) : impl_(std::make_unique<Impl>(parent)) {}

ModularSetAnalyzer::~ModularSetAnalyzer() = default;

ModularSetAnalyzer::ModularSetAnalyzer(ModularSetAnalyzer&&) noexcept = default;
ModularSetAnalyzer& ModularSetAnalyzer::operator=(ModularSetAnalyzer&&) noexcept = default;

ModularSet ModularSetAnalyzer::operator()(const ExprPtr& expr) const {
  auto entry = impl_->VisitExpr(expr);
  return {entry.coeff, entry.base};
}

void ModularSetAnalyzer::Update(const VarPtr& var, const ModularSet& info) {
  CHECK(info.coeff >= 0) << "ModularSet coeff must be non-negative, got " << info.coeff;
  impl_->Update(var, {info.coeff, info.base});
}

void ModularSetAnalyzer::Unbind(const VarPtr& var) { impl_->Unbind(var); }

std::function<void()> ModularSetAnalyzer::EnterConstraint(const ExprPtr& constraint) {
  return impl_->EnterConstraint(constraint);
}

}  // namespace arith
}  // namespace ir
}  // namespace pypto

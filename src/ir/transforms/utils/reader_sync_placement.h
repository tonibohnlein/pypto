/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef SRC_IR_TRANSFORMS_UTILS_READER_SYNC_PLACEMENT_H_
#define SRC_IR_TRANSFORMS_UTILS_READER_SYNC_PLACEMENT_H_

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "pypto/ir/transforms/base/visitor.h"
#include "src/ir/transforms/utils/regional_reader_sync.h"

namespace pypto::ir::sync {

// Placement archives number lexical statement occurrences in the original
// owner. A statement shared by multiple occurrences is ambiguous as a cut.
class OriginalSyncCutInventory : public IRVisitor {
 public:
  std::vector<const Stmt*> cuts;

  void VisitStmt(const StmtPtr& statement) override;
  void VisitExpr(const ExprPtr&) override {}

  int32_t Ordinal(const Stmt* statement) const;
  const Stmt* At(int32_t ordinal) const;

 private:
  std::map<const Stmt*, size_t> ordinals_;
  std::set<const Stmt*> ambiguous_;
};

inline constexpr char kClosedPlanTag[] = "pypto.closed_prefix_plan";
inline constexpr char kClosedPlanTarget[] = "pypto.closed_prefix_plan.target";
inline constexpr char kClosedPlanEvidence[] = "pypto.closed_prefix_plan.evidence";
inline constexpr char kClosedPlanCommands[] = "pypto.closed_prefix_plan.commands";
inline constexpr char kClosedPlanArms[] = "pypto.closed_prefix_plan.arms";
inline constexpr char kReaderPlanCuts[] = "pypto.closed_prefix_plan.reader_cuts";
inline constexpr char kReaderPlanIds[] = "pypto.closed_prefix_plan.reader_ids";
inline constexpr size_t kClosedPlanBytes = 16 * 1024 * 1024;

bool IsClosedPlanAttribute(const std::string& key);

// Cut roles and guards are rederived from the retained original token SSA.
// The wire records the stripped owner's lexical coordinates as a check on
// rebinding. The retained wait becomes a same-position placeholder.
struct ReaderPlanWire {
  std::vector<int32_t> cuts;
  std::vector<int32_t> ids;
  std::string evidence;
};

std::vector<int32_t> ReaderPlanCuts(const FunctionPtr& owner, const RegionalReaderProtocol* regional,
                                    const RetainedReaderProtocol* retained);
std::vector<uint8_t> SerializeReaderPlan(const FunctionPtr& original, const std::string& target,
                                         const ReaderPlanWire& wire);
ReaderPlanWire ReadReaderPlan(const FunctionPtr& envelope);

// A join can be rebuilt by sync insertion. Its unchanged guard and original
// payload identify the lexical cut in the rewritten statement sequence.
struct ReaderCut {
  explicit ReaderCut(StmtPtr anchor);
  bool Matches(const StmtPtr& candidate) const;

  StmtPtr original;

 private:
  IfStmtPtr branch_;
  StmtPtr payload_;
};

struct RegionalReaderPlacement {
  RegionalReaderProtocol protocol;
  int forward;
  std::optional<int> ack;
};

struct BoundReaderTransport {
  RetainedReaderTransport transport;
  int id;
};

struct RetainedReaderPlacement {
  std::vector<BoundReaderTransport> transports;
};

using ReaderSyncPlacement = std::variant<RegionalReaderPlacement, RetainedReaderPlacement>;

// IDs in a reloaded placement are supplied by value. Guard and cut roles
// always come from the checked original token SSA. Each call adds bank
// exclusions for the remaining parent and child allocations.
ReaderSyncPlacement BindReaderSyncPlacement(const RegionalReaderProtocol* regional,
                                            const RetainedReaderProtocol* retained, const std::string& target,
                                            const std::optional<std::vector<int>>& eligible,
                                            SyncNativeReservations unavailable,
                                            SyncNativeReservations& reservations,
                                            PhysicalSyncRealization& receipt,
                                            const std::vector<int32_t>* loaded_ids);

std::vector<int32_t> ReaderPlacementIds(const ReaderSyncPlacement& placement);

// Both alternatives check the rebound frame and the wait-to-next-set
// witness in the remaining physical code before inserting literal scripts.
FunctionPtr MaterializeReaderSyncPlacement(const FunctionPtr& physical, const ReaderSyncPlacement& placement,
                                           const std::string& target, PhysicalSyncRealization& receipt);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_READER_SYNC_PLACEMENT_H_

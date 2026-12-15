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

#ifndef PYPTO_BACKEND_COMMON_BUFFER_SYNC_CONTRACT_H_
#define PYPTO_BACKEND_COMMON_BUFFER_SYNC_CONTRACT_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/sync/isa_macro_resources.h"

namespace pypto::backend {
class Backend;
struct BufferSyncByteWindow {
  int64_t begin, end;
};

// Additional accesses of the selected native implementation, not operands or
// allocator reservations. Physical byte coordinates share the ordinary storage
// domain. A conservative enclosure must not become an exact footprint/selector.
// Factory-owned BufferSyncImplementation publishes this inventory immutably.
struct BufferSyncImplicitEffect {
  ir::MemorySpace space;
  int64_t begin, end;
  ir::BufferAccess data;
  const char* provenance;
  bool exact_footprint;
  // An explicit operand or peer reservation must still avoid the native
  // workspace even when the selected payload touches a smaller prefix.
  BufferSyncByteWindow reserved_workspace;
};
// Physical backing of the select data operands and destination. Dense means
// all three are known to have no subview backing.
enum class SelectBacking { Unknown, Dense, Subview };

// Operation identity shared with Buffer emission. This does not qualify effects,
// target execution, aliases, readiness or synchronization ownership.
const char* BufferNativeOperation(const ir::CallPtr& call, SelectBacking backing = SelectBacking::Unknown);

// Identifies the operand that will require invocation-wide read-only evidence
// if the cached scalar pointer recipe qualifies. Discovery uses this before
// target and placement are available; it cannot validate or certify the call.
std::optional<size_t> CachedBufferGmReadOperand(const ir::CallPtr& call);

// Static native NZ-to-ND FP32 FIX writeback shape. The caller must
// independently prove actual descriptor state, coordinates and GM identity.
bool IsA2A3FullRowAccStore(const ir::CallPtr& call);

// The native variant touches the first element in each explicit Vec operand
// under the specified nonempty transfer or runtime descriptor premise.
// The certificate says nothing about dynamic extent bounds or GM addresses.
enum class VecFirstElement { Unavailable, NonEmptyTransfer, NonEmptyOperands, RowReductionWithoutScratch };

// Per-operand access and coverage contract of the selected native variant.
// A write operand does NOT imply definite_overwrite (e.g., scratch buffers or
// partial/indexed writes); solvers consume these flags directly.
struct BufferOperandSyncContract {
  bool may_read = false;
  bool may_write = false;
  bool definite_overwrite = false;
  bool witnesses_first_element = false;
  /// Native read repeat granularity in bytes (0 = exact descriptor extent).
  /// When nonzero (e.g. 256 bytes for A2/A3 TCMP 64-element FP32 repeats), the
  /// native instruction may read ceil(bytes / read_granularity_bytes) * read_granularity_bytes
  /// starting at the operand base address, and that rounded span must fit UB capacity.
  int64_t read_granularity_bytes = 0;
  /// A certified contiguous native read/write prefix, measured from the operand origin.
  int64_t access_prefix_bytes = 0;
};

// Explicit three-state resolution of ISA macro signal resource claims.
// Unknown fails closed: a missing catalog entry never certifies a macro as signal-free.
enum class IsaClaimResolutionKind { Unknown, SignalFree, KnownReservations };

struct IsaClaimResolution {
  IsaClaimResolutionKind kind = IsaClaimResolutionKind::Unknown;
  std::vector<sync::IsaResourceClaim> claims;
};

// Selected backend native implementation shared by Buffer codegen and AutoSync.
// Carries the execution pipe, variant identity for ISA resource-claim matching,
// explicit/implicit native effects, and scalar/accumulator contract properties.
struct BufferNativeVariant {
  const char* native_op = nullptr;
  std::string macro;
  std::string variant_id;
  ir::PipeType pipe = ir::PipeType::ALL;
  bool sync_qualified = true;
  std::string sync_rejection_reason;
  bool signal_free_certified = false;
  bool accumulator_size_eligible = false;
  bool produces_ready_scalar = false;
  bool requires_read_only_gm = false;
  VecFirstElement vec_first_element = VecFirstElement::Unavailable;
  std::vector<BufferOperandSyncContract> operand_contracts;
  std::vector<BufferSyncImplicitEffect> implicit_effects;
  // Captured from the selected backend when the row-broadcast implementation
  // is qualified. Explicit workspace placement must use this same contract.
  std::optional<BufferSyncByteWindow> row_broadcast_scratch;
};

// Factory-owned variant evidence. Resource lookup cannot rebind a selection to
// another core/target or fabricate an audited signal-free macro.
class BufferSyncImplementation {
 public:
  const BufferNativeVariant& Variant() const { return variant_; }
  const char* NativeOperation() const { return variant_.native_op; }
  const std::string& VariantId() const { return variant_.variant_id; }
  bool SignalFreeCertified() const { return variant_.signal_free_certified; }
  ir::PipeType Pipe() const { return variant_.pipe; }
  bool AccumulatorSizeEligible() const { return variant_.accumulator_size_eligible; }
  // Only a selected blocking scalar instruction may publish its SSA result
  // after the protected payload cut. NoAccess or Value alone proves readiness.
  bool ProducesReadyScalar() const { return variant_.produces_ready_scalar; }
  bool RequiresReadOnlyGM() const { return variant_.requires_read_only_gm; }
  VecFirstElement FirstElement() const { return variant_.vec_first_element; }
  const std::vector<BufferOperandSyncContract>& OperandContracts() const { return variant_.operand_contracts; }
  const BufferOperandSyncContract& OperandContract(size_t argument) const {
    CHECK(argument < variant_.operand_contracts.size()) << "Operand contract index out of range";
    return variant_.operand_contracts[argument];
  }
  IsaClaimResolution ResolveClaims() const;
  std::vector<sync::IsaResourceClaim> Claims() const;
  const std::vector<BufferSyncImplicitEffect>& ImplicitEffects() const { return variant_.implicit_effects; }

 private:
  friend BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr&, ir::FunctionType,
                                                                 const std::string&, SelectBacking);
  friend BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr&, ir::FunctionType,
                                                                 const Backend&, SelectBacking);
  static BufferSyncImplementation Select(const ir::CallPtr&, ir::FunctionType, const Backend*,
                                         const std::string& target, SelectBacking backing);
  BufferSyncImplementation(BufferNativeVariant variant, ir::FunctionType core, std::string target,
                           const Backend* selected)
      : variant_(std::move(variant)), core_(core), target_(std::move(target)), backend_(selected) {}
  BufferNativeVariant variant_;
  ir::FunctionType core_;
  std::string target_;
  const Backend* backend_;
};
// Input is a registry-validated Buffer call. Select only existing single-pipe
// variants; geometry/readiness/modes remain the importer's obligation. Unknown
// targets retain conservative mathematics without accumulator protection only
// when their effects are target-independent. Target-specific implicit effects
// require a selected contract; Claims() always refuses unknown physical targets.
BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr& call, ir::FunctionType core,
                                                        const std::string& target,
                                                        SelectBacking backing = SelectBacking::Unknown);

BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr& call, ir::FunctionType core,
                                                        const Backend& selected,
                                                        SelectBacking backing = SelectBacking::Unknown);

// Static payload qualification shared by exact and conservative consumers.
// The original immutable call owns every operand, including Tensor GM operands,
// descriptor metadata and scalar coordinate expressions. Effects come from the
// registry after call validation; none are inferred from an operand's type or
// from a missing effect declaration. Native implicit effects are separately
// retained by the selected implementation. This establishes neither operand
// footprint coverage nor readiness, alias separation, loop membership or reuse.
// Those capabilities remain separate; in particular there is no trip count or
// normalized occurrence frame in this contract.
enum class BufferSyncOperationKind { Payload, Descriptor, ReadyScalar };

// Requested descriptor/placement evidence for a stronger local byte window.
// The operation selection alone does not establish any of these windows.
enum class VecNativeBytePattern { Enclosure, ScalarPoint, Transfer, InsertRow, StaticDense, PaddedSingleRow };

class BufferSyncOperation {
 public:
  const ir::CallPtr& Operation() const { return operation_; }
  BufferSyncOperationKind Kind() const { return kind_; }
  // Qualified metadata/SPMD recipes issue no asynchronous payload or flags.
  bool SignalFree() const { return kind_ != BufferSyncOperationKind::Payload; }
  const BufferSyncImplementation& Implementation() const {
    CHECK(implementation_) << "Descriptor/scalar contracts have no payload implementation";
    return *implementation_;
  }
  std::optional<size_t> ReadOnlyGMOperand() const;
  const std::vector<ir::BufferArgEffect>& ArgumentEffects() const { return argument_effects_; }
  VecNativeBytePattern VecBytePattern(size_t argument) const;
  const ir::BufferResultSpec& Result() const { return result_; }

 private:
  friend BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr&, ir::FunctionType,
                                                         const std::string&, SelectBacking);
  friend BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr&, ir::FunctionType, const Backend&,
                                                         SelectBacking);
  template <typename Target>
  static BufferSyncOperation Describe(const ir::CallPtr&, ir::FunctionType, const Target&,
                                      SelectBacking backing);
  friend std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr&,
                                                                        const std::string&);
  friend std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr&, const Backend&);
  template <typename Target>
  static std::optional<BufferSyncOperation> NonPayload(const ir::CallPtr&, const Target&);
  BufferSyncOperation(ir::CallPtr operation, std::optional<BufferSyncImplementation> implementation,
                      std::vector<ir::BufferArgEffect> effects, ir::BufferResultSpec result,
                      BufferSyncOperationKind kind)
      : operation_(std::move(operation)),
        implementation_(std::move(implementation)),
        argument_effects_(std::move(effects)),
        result_(result),
        kind_(kind) {}
  ir::CallPtr operation_;
  std::optional<BufferSyncImplementation> implementation_;
  std::vector<ir::BufferArgEffect> argument_effects_;
  ir::BufferResultSpec result_;
  BufferSyncOperationKind kind_;
};
// Qualifies the existing single-pipe payload subset. Unsupported implementations
// refuse; malformed IR/registration errors propagate. Allocations and views are
// not payloads and retain their existing result/alias/metadata interpretation.
BufferSyncOperation QualifyBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                               const std::string& target,
                                               bool verify_readonly_gm_in_unit = false,
                                               SelectBacking backing = SelectBacking::Unknown);

BufferSyncOperation QualifyBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                               const Backend& selected,
                                               bool verify_readonly_gm_in_unit = false,
                                               SelectBacking backing = SelectBacking::Unknown);

// Inspect the selected native effects before caller qualification. The caller
// must discharge Implementation().RequiresReadOnlyGM() before binding a plan.
BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                                const std::string& target,
                                                SelectBacking backing = SelectBacking::Unknown);

BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                                const Backend& selected,
                                                SelectBacking backing = SelectBacking::Unknown);

// Placement evidence is separate from selected instruction semantics. A supplied
// half-open hull must enclose every admitted address of this operand; absence
// means unavailable, never empty. Only matching local spaces require a hull.
void RequireBufferSyncWorkspaceSeparation(
    const BufferSyncOperation& operation,
    const std::function<std::optional<BufferSyncByteWindow>(const ir::ExprPtr&)>& window);

// Recognize the existing emitted alloc/view/valid-metadata/SPMD recipes. Registry
// effects/result behavior remain authoritative. The selected native recipe
// additionally establishes synchronous descriptor evaluation or an ABI-ready
// scalar result, and no signal ownership. This never infers safety from NoAccess
// alone. Runtime descriptor bounds remain execution preconditions. Unknown forms
// return no contract; malformed known forms propagate validation errors.
std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr& call,
                                                               const std::string& target);

std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr& call,
                                                               const Backend& selected);

enum class LocalSyncNativeRecipes { None, A2A3, A5Dma };

struct LocalSyncExecutionContract {
  bool scalar_prefix_serialized;
  const char* terminal_completion_op;
  bool set_completes_source_prefix;
  bool wait_consumes_before_advance;
  bool vector_gm_fence_completes_local_pipes;
  bool hard_mix_completes_local_pipes;
  bool (*is_local_pipe)(ir::FunctionType, ir::PipeType);
  LocalSyncNativeRecipes native_recipes = LocalSyncNativeRecipes::None;
  const char* (*local_barrier_op)(ir::FunctionType, ir::PipeType) = nullptr;
  BufferSyncByteWindow row_broadcast_scratch{0, 0};
};
// A missing target contract never certifies completion or physical ownership.
const LocalSyncExecutionContract& RequireLocalSyncExecutionContract(const Backend& selected);
// Resolve a serialized target identity against the registered backends.
const LocalSyncExecutionContract& RequireLocalSyncExecutionContract(const std::string& target);
bool HasA2A3LocalSyncRecipes(const Backend* selected);
bool HasA2A3LocalSyncRecipes(const std::string& target);

// Backend instruction legality is narrower than the catalog's bank prototypes.
bool IsA2A3LocalSyncPipe(ir::FunctionType core, ir::PipeType pipe);
// Resolve the target-owned same-pipe completion barrier op (nullptr for PipeType::S).
const char* A2A3LocalSyncBarrierOp(ir::FunctionType core, ir::PipeType pipe);
const char* RequireLocalSyncBarrierOp(const std::string& target, ir::FunctionType core, ir::PipeType pipe);
// Shared native variant selector consumed by Buffer codegen and AutoSync.
// Always resolves native_op/macro when available; sets sync_qualified=false with
// an explicit sync_rejection_reason when the variant is emitted by codegen but
// does not yet have a qualified AutoSync contract.
BufferNativeVariant SelectBufferNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                              const Backend* selected, const std::string& target = {},
                                              SelectBacking backing = SelectBacking::Unknown);
BufferNativeVariant SelectBufferNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                              const Backend& selected,
                                              SelectBacking backing = SelectBacking::Unknown);
// Resolve native ISA resource claims with explicit Unknown / SignalFree / KnownReservations.
IsaClaimResolution ResolveIsaMacroClaims(const Backend& backend, const std::string& macro,
                                         const std::string& variant_id, bool signal_free_certified,
                                         ir::FunctionType core);
}  // namespace pypto::backend
#endif  // PYPTO_BACKEND_COMMON_BUFFER_SYNC_CONTRACT_H_

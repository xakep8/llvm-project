//===- CIRCheckReachableThrows.cpp - Find kernel-reachable throws ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_CIRCHECKREACHABLETHROWS
#include "clang/CIR/Dialect/Passes.h.inc"
} // namespace mlir

namespace {

static cir::FuncOp lookupFunc(ModuleOp module, StringRef name) {
  return module.lookupSymbol<cir::FuncOp>(name);
}

static cir::FuncOp lookupFunc(ModuleOp module, FlatSymbolRefAttr name) {
  return lookupFunc(module, name.getValue());
}

static mlir::Value findAlloca(mlir::Value address) {
  while (auto cast = address.getDefiningOp<cir::CastOp>()) {
    if (!cast.isAllocaPreservingCast())
      return {};
    address = cast.getSrc();
  }
  return address.getDefiningOp<cir::AllocaOp>() ? address : mlir::Value();
}

static bool
collectIndirectTargets(ModuleOp module, mlir::Value value,
                       llvm::SmallVectorImpl<cir::FuncOp> &targets,
                       llvm::SmallPtrSetImpl<Operation *> &activeValues);

static bool
collectStoredTargets(ModuleOp module, mlir::Value address,
                     llvm::SmallVectorImpl<cir::FuncOp> &targets,
                     llvm::SmallPtrSetImpl<Operation *> &activeValues) {
  mlir::Value alloca = findAlloca(address);
  if (!alloca)
    return false;

  llvm::SmallVector<mlir::Value, 4> addresses{alloca};
  llvm::SmallPtrSet<Operation *, 4> addressDefs;
  addressDefs.insert(alloca.getDefiningOp());

  for (size_t i = 0; i != addresses.size(); ++i) {
    for (Operation *user : addresses[i].getUsers()) {
      auto cast = dyn_cast<cir::CastOp>(user);
      if (cast && cast.getSrc() == addresses[i] &&
          cast.isAllocaPreservingCast() && addressDefs.insert(cast).second)
        addresses.push_back(cast.getResult());
    }
  }

  bool foundStore = false;
  bool fullyResolved = true;
  for (mlir::Value alias : addresses) {
    for (Operation *user : alias.getUsers()) {
      if (auto store = dyn_cast<cir::StoreOp>(user)) {
        if (store.getAddr() != alias) {
          fullyResolved = false;
          continue;
        }
        foundStore = true;
        fullyResolved &= collectIndirectTargets(module, store.getValue(),
                                                targets, activeValues);
        continue;
      }

      if (auto cast = dyn_cast<cir::CastOp>(user)) {
        if (cast.getSrc() == alias && cast.isAllocaPreservingCast())
          continue;
        fullyResolved = false;
        continue;
      }

      if (isa<cir::LoadOp, cir::LifetimeStartOp, cir::LifetimeEndOp>(user))
        continue;

      fullyResolved = false;
    }
  }

  return foundStore && fullyResolved;
}

static bool
collectIndirectTargets(ModuleOp module, mlir::Value value,
                       llvm::SmallVectorImpl<cir::FuncOp> &targets,
                       llvm::SmallPtrSetImpl<Operation *> &activeValues) {
  Operation *def = value.getDefiningOp();
  if (!def || !activeValues.insert(def).second)
    return false;
  auto removeValue = llvm::scope_exit([&] { activeValues.erase(def); });

  if (auto getGlobal = dyn_cast<cir::GetGlobalOp>(def)) {
    if (cir::FuncOp target = lookupFunc(module, getGlobal.getName())) {
      targets.push_back(target);
      return true;
    }
    return false;
  }

  if (auto constant = dyn_cast<cir::ConstantOp>(def)) {
    if (auto view = dyn_cast<cir::GlobalViewAttr>(constant.getValue())) {
      if (cir::FuncOp target = lookupFunc(module, view.getSymbol())) {
        targets.push_back(target);
        return true;
      }
    }
    return false;
  }

  if (auto cast = dyn_cast<cir::CastOp>(def))
    return collectIndirectTargets(module, cast.getSrc(), targets, activeValues);

  if (auto select = dyn_cast<cir::SelectOp>(def)) {
    bool trueResolved = collectIndirectTargets(module, select.getTrueValue(),
                                               targets, activeValues);
    bool falseResolved = collectIndirectTargets(module, select.getFalseValue(),
                                                targets, activeValues);
    return trueResolved && falseResolved;
  }

  if (auto load = dyn_cast<cir::LoadOp>(def))
    return collectStoredTargets(module, load.getAddr(), targets, activeValues);

  return false;
}

static bool hasCompatibleType(cir::FuncType expected, cir::FuncType actual) {
  if (expected == actual)
    return true;
  if (expected.isVarArg() != actual.isVarArg() ||
      expected.getNumInputs() != actual.getNumInputs() ||
      expected.getReturnTypes() != actual.getReturnTypes())
    return false;

  for (auto [expectedArg, actualArg] :
       llvm::zip_equal(expected.getInputs(), actual.getInputs())) {
    if (expectedArg != actualArg && (!isa<cir::PointerType>(expectedArg) ||
                                     !isa<cir::PointerType>(actualArg)))
      return false;
  }
  return true;
}

struct CIRCheckReachableThrowsPass
    : public impl::CIRCheckReachableThrowsBase<CIRCheckReachableThrowsPass> {
  using CIRCheckReachableThrowsBase::CIRCheckReachableThrowsBase;

  void runOnOperation() override;
};

void CIRCheckReachableThrowsPass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTableCollection symbolTables;
  llvm::SmallPtrSet<Operation *, 16> discovered;
  llvm::SmallVector<cir::FuncOp, 16> worklist;
  llvm::SmallVector<cir::FuncOp, 16> addressTakenFunctions;
  llvm::SmallPtrSet<Operation *, 16> addressTakenSet;

  auto rememberAddressTaken = [&](cir::FuncOp func) {
    if (func && addressTakenSet.insert(func).second)
      addressTakenFunctions.push_back(func);
  };
  auto enqueue = [&](cir::FuncOp func) {
    if (func && discovered.insert(func).second)
      worklist.push_back(func);
  };

  module.walk([&](cir::GetGlobalOp getGlobal) {
    rememberAddressTaken(lookupFunc(module, getGlobal.getName()));
  });
  for (cir::GlobalOp global : module.getOps<cir::GlobalOp>()) {
    if (std::optional<Attribute> initialValue = global.getInitialValue()) {
      initialValue->walk([&](cir::GlobalViewAttr view) {
        rememberAddressTaken(lookupFunc(module, view.getSymbol()));
      });
    }
  }

  for (cir::FuncOp func : module.getOps<cir::FuncOp>()) {
    if (func.getCallingConv() == cir::CallingConv::AMDGPUKernel)
      enqueue(func);
  }

  bool foundReachableThrow = false;
  while (!worklist.empty()) {
    cir::FuncOp func = worklist.pop_back_val();

    if (std::optional<StringRef> aliasee = func.getAliasee()) {
      enqueue(lookupFunc(module, *aliasee));
      continue;
    }

    if (func.isDeclaration())
      continue;

    func.walk([&](Operation *op) {
      if (isa<cir::ThrowOp, cir::TryThrowOp>(op)) {
        op->emitError("throw is reachable from an AMDGPU kernel");
        foundReachableThrow = true;
        return;
      }

      auto call = dyn_cast<cir::CIRCallOpInterface>(op);
      if (!call)
        return;

      if (!call.isIndirect()) {
        auto callInterface = cast<CallOpInterface>(op);
        Operation *callee = callInterface.resolveCallableInTable(&symbolTables);
        if (auto calleeFunc = dyn_cast_or_null<cir::FuncOp>(callee))
          enqueue(calleeFunc);
        return;
      }

      llvm::SmallVector<cir::FuncOp, 4> targets;
      llvm::SmallPtrSet<Operation *, 8> activeValues;
      bool fullyResolved = collectIndirectTargets(
          module, call.getIndirectCall(), targets, activeValues);
      for (cir::FuncOp target : targets)
        enqueue(target);
      if (fullyResolved)
        return;

      auto pointerType =
          dyn_cast<cir::PointerType>(call.getIndirectCall().getType());
      auto expectedType =
          pointerType ? dyn_cast<cir::FuncType>(pointerType.getPointee())
                      : cir::FuncType();
      for (cir::FuncOp candidate : addressTakenFunctions) {
        if (!expectedType ||
            hasCompatibleType(expectedType, candidate.getFunctionType()))
          enqueue(candidate);
      }
    });
  }

  if (foundReachableThrow)
    signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> mlir::createCIRCheckReachableThrowsPass() {
  return std::make_unique<CIRCheckReachableThrowsPass>();
}

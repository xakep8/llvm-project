// RUN: %clang_cc1 -std=c++17 -triple spirv64-intel -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s -DAS=9
// RUN: %clang_cc1 -std=c++17 -triple avr -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s -DAS=1

struct X {
  ~X();
};

void throw_int() { throw 1; }

void throw_object() { throw X{}; }

// CHECK-LABEL: define{{.*}} void @_Z9throw_intv()
// CHECK: call{{.*}} void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr{{.*}} @_ZTIi, ptr addrspace([[AS]]) null)
// CHECK: declare{{.*}} void @__cxa_throw(ptr{{.*}}, ptr{{.*}}, ptr addrspace([[AS]]))
// CHECK-LABEL: define{{.*}} void @_Z12throw_objectv()
// CHECK: call{{.*}} void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr{{.*}} @_ZTI1X, ptr addrspace([[AS]]) @_ZN1XD1Ev)

// Copyright 2026 Ching-Yao Tang
//
// Sequential CPU solver, selected with -arch cpu3.
//
// Unlike -arch cpu and -arch cpu2, the depth-first search and the branch-and-bound loop
// are written directly against VStore and PIR rather than composed from the SearchTree,
// BAB and SplitStrategy abstract domains. Propagation is change-driven: a worklist
// re-runs only the constraints whose variables changed, and the search seeds it from the
// branching decisions themselves instead of recording which domains a backtrack touched.
//
// Solver state is split by write ownership -- SharedProblem is built once and then read
// only, Worker holds everything one search thread mutates -- so a multi-threaded variant
// can reuse the search loop unchanged.

#ifndef TURBO_CPU_SOLVING_PARALLEL_HPP
#define TURBO_CPU_SOLVING_PARALLEL_HPP

#include "common_solving.hpp"
#include "lala/light_branch.hpp"

namespace cpu3 {

using CPT      = CP<Itv>;
using IStore   = typename CPT::IStore;
using IProp    = typename CPT::IProp;
using LIStore  = typename CPT::LIStore;
using BasicAlloc = typename CPT::basic_allocator_type;
using StoreAlloc = typename IStore::allocator_type;   // store.snapshot() returns snapshot_type<StoreAlloc>
using value_t  = typename Itv::LB::value_type;
using LB2      = typename Itv::LB::local_type;   // lower-bound lattice ZLB: meet = max
using UB2      = typename Itv::UB::local_type;   // upper-bound lattice ZUB: meet = min
using StrategiesType = battery::vector<lala::StrategyType<BasicAlloc>, BasicAlloc>;

} // namespace cpu3

void cpu_solve3(const Configuration<battery::standard_allocator>& config) {
  std::cout << "% Solver: cpu_solve3 \n" << std::endl;
  auto start = std::chrono::steady_clock::now();

  CP<Itv> cp(config);
  cp.config.or_nodes = 1;              // single-threaded
  cp.preprocess();                     // pointers to cp.store / cp.iprop are only valid after this
  if(cp.iprop->is_bot()) {
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }

  // TODO(Task 2+): the solving loop. This shell only runs preprocessing.
  cp.print_final_solution();
  cp.print_mzn_statistics();
}

#endif

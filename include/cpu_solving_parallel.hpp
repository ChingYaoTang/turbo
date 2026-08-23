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

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all
 *  search threads. */
struct SharedProblem {
  // Not const: PIR::deduce_mask mutates the store through `sub` (pir.hpp:745 is non-const).
  // A multi-threaded variant moves this member into Worker: each search thread needs its own
  // PIR shell pointing at its own store, while the bytecodes stay shared through
  // battery::root_ptr (see the enable_sharing path in pir.hpp:192-200).
  IProp& iprop;
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // 3 * C ints
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType& strategies;
  int   first_strategy;                // skip the EPS strategy: eps_var_order != "default" ? 1 : 0
  AVar  obj_var;                       // = cp.minimize_obj_var; untyped means a satisfaction problem
  AType var_aty;                       // = cp.store->aty(), needed to build AVar{var_aty, i}

  SharedProblem(IProp& iprop, int num_vars, const StrategiesType& strategies,
                int first_strategy, AVar obj_var, AType var_aty)
   : iprop(iprop)
   , num_vars(num_vars)
   , num_constraints(iprop.num_deductions())
   , csr()
   , csr_offset(num_vars + 1, 0)
   , strategies(strategies)
   , first_strategy(first_strategy)
   , obj_var(obj_var)
   , var_aty(var_aty)
  {
    // A constraint x = y op z depends on at most three distinct variables.
    // Standard CSR build: count, prefix-sum, scatter.
    auto for_each_dep = [&](int c, auto f) {
      auto bc = iprop.load_deduce(c);
      int vx = bc.x.vid(), vy = bc.y.vid(), vz = bc.z.vid();
      f(vx);
      if(vy != vx) { f(vy); }
      if(vz != vx && vz != vy) { f(vz); }
    };
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ ++csr_offset[v + 1]; });
    }
    for(int v = 0; v < num_vars; ++v) { csr_offset[v + 1] += csr_offset[v]; }
    csr.resize(csr_offset[num_vars]);
    battery::vector<int> cursor(csr_offset);
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ csr[cursor[v]++] = c; });
    }
  }

  // Copy and move construction are disabled. WorklistQueue binds const references straight
  // into this object's csr and csr_offset vectors; moving or copying a SharedProblem would
  // leave a live WorklistQueue pointing at a vector that has been emptied or left behind,
  // silently turning into zero constraints instead of a crash. Pass SharedProblem by
  // reference, never by value.
  SharedProblem(const SharedProblem&) = delete;
  SharedProblem(SharedProblem&&) = delete;
};

/** Per-worker propagation queue. The CSR lives in SharedProblem; this only binds const
 *  references to it. The public interface matches lala-core's WorklistFixpointCPU,
 *  minus the CSR ownership. */
class WorklistQueue {
  const battery::vector<int>& csr;
  const battery::vector<int>& csr_offset;
  battery::vector<int>  queue;      // ring FIFO, capacity = max(C, 1)
  battery::vector<char> in_queue;   // de-duplication flags
  int head, tail, count, cap, nconsts;

public:
  explicit WorklistQueue(const SharedProblem& P)
   : csr(P.csr), csr_offset(P.csr_offset)
   , queue(P.num_constraints > 0 ? P.num_constraints : 1)
   , in_queue(P.num_constraints, (char)0)
   , head(0), tail(0), count(0)
   , cap(P.num_constraints > 0 ? P.num_constraints : 1)
   , nconsts(P.num_constraints)
  {}

  void push(int c) {
    if(!in_queue[c]) { in_queue[c] = 1; queue[tail] = c; tail = (tail + 1) % cap; ++count; }
  }
  int pop() {
    int c = queue[head]; head = (head + 1) % cap; in_queue[c] = 0; --count; return c;
  }
  /** Enqueue every constraint that depends on variable `vid`. */
  void activate(int vid) {
    for(int k = csr_offset[vid]; k < csr_offset[vid + 1]; ++k) { push(csr[k]); }
  }
  void activate_all() { for(int c = 0; c < nconsts; ++c) { push(c); } }
  void reset()        { while(count > 0) { pop(); } }
  bool empty() const  { return count == 0; }

  /** Drain the queue to a fixpoint. run(c) executes constraint c and must call activate()
   *  for every variable it changed. must_stop() allows an early exit (e.g. the store became
   *  bot), which can leave stale entries behind -- the caller clears them with reset() when
   *  backtracking. \return the number of pops. */
  template <class Run, class Stop>
  int fixpoint(const Run& run, const Stop& must_stop) {
    int iterations = 0;
    while(!empty() && !must_stop()) { run(pop()); ++iterations; }
    return iterations;
  }
};

/** Search state owned by a single thread. A multi-threaded variant gives each thread its
 *  own instance; nothing here is shared. */
struct Worker {
  // Domain state
  IStore& store;
  // The type must be snapshot_type<StoreAlloc>: VStore::snapshot(alloc) returns
  // snapshot_type<decltype(alloc)>, and we pass store.get_allocator() (= StoreAlloc),
  // not BasicAlloc.
  //
  // PLACEHOLDER VALUE: the constructor below takes this snapshot immediately, before the
  // root node has been propagated, so at construction time it captures the unpropagated
  // domains rather than the real root. Whoever adds backtracking must re-take this snapshot
  // (store.snapshot(...)) after the root fixpoint completes and before anything reads or
  // restores from it. Skipping that re-take will not crash -- the field will already hold a
  // value -- it will just make backtracking silently restore to the weaker, unpropagated
  // root instead of the real one.
  IStore::snapshot_type<StoreAlloc> root_snapshot;
  // The cursor values to restore on backtracking. Without subproblem splitting the root is
  // the whole tree, so these stay at their initial values.
  int root_strategy;
  int root_next_var;

  // Search state
  battery::vector<lala::LightBranch<Itv>> decisions;
  int depth;
  int current_strategy;
  int next_unassigned_var;

  // Propagation state
  WorklistQueue wl;

  // Branch-and-bound state
  bool    has_best;
  value_t best_bound;
  LIStore& best_store;

  // Statistics
  Statistics<BasicAlloc>& stats;

  Worker(const SharedProblem& P, IStore& store, LIStore& best_store, Statistics<BasicAlloc>& stats)
   : store(store)
   , root_snapshot(store.snapshot(store.get_allocator()))
   , root_strategy(P.first_strategy), root_next_var(0)
   , decisions(64)
   , depth(0)
   , current_strategy(P.first_strategy), next_unassigned_var(0)
   , wl(P)
   , has_best(false), best_bound(0)
   , best_store(best_store)
   , stats(stats)
  {}
};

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

  cpu3::SharedProblem P(
    *cp.iprop,
    cp.store->vars(),
    cp.split->strategies_(),
    cp.config.eps_var_order != "default" ? 1 : 0,   // skip the EPS strategy (design spec 4.4)
    cp.minimize_obj_var,
    cp.store->aty());
  cpu3::Worker W(P, *cp.store, *cp.best, cp.stats);

  auto run = [&](int c) {
    auto bc  = P.iprop.load_deduce(c);
    int mask = P.iprop.deduce_mask(bc);
    if(mask & 0b100) { W.wl.activate(bc.x.vid()); }
    if(mask & 0b010) { W.wl.activate(bc.y.vid()); }
    if(mask & 0b001) { W.wl.activate(bc.z.vid()); }
  };

  // Root node: one full propagation.
  W.wl.activate_all();
  auto t = W.stats.start_timer_host();
  W.stats.fixpoint_iterations += W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
  W.stats.stop_timer(Timer::FIXPOINT, t);
  W.stats.nodes++;
  W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
  if(W.store.is_bot()) { W.stats.fails++; }
  // NOTE: W.root_snapshot still holds the placeholder value taken in Worker's constructor,
  // before this propagation ran. Once a search loop exists, it must re-take the snapshot
  // here -- after the root fixpoint above, before any branching -- or backtracking will
  // silently restore to that weaker, unpropagated root.
  cp.print_final_solution();
  cp.print_mzn_statistics();
}

#endif

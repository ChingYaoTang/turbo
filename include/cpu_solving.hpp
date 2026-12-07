// Copyright 2026 Ching-Yao Tang
//
// Sequential CPU solver, selected with -arch cpu3.
//
// The depth-first search and the branch-and-bound loop are written directly against VStore and
// PIR: this file owns the decision stack, the node counting and the backtracking, and drives the
// abstract domains only through propagation, domain access and snapshot/restore of the store.
// Propagation is change-driven: a worklist re-runs only the constraints whose variables changed,
// and the search seeds it from the branching decisions themselves instead of recording which
// domains a backtrack touched.
// It is also the architecture a CPU-only build can run: the other entry point compiles to a stub
// that refuses to solve without a CUDA compiler (barebones_dive_and_solve.hpp:1073-1077).
//
// Solver state is split by write ownership:
// SharedProblem is built once and then read only,
// SharedProgress is the little that every search thread writes, behind atomics,
// Worker holds everything one search thread mutates,
// so a multi-threaded variant can reuse the search loop with only the entry point rewritten.

#ifndef TURBO_CPU_SOLVING_HPP
#define TURBO_CPU_SOLVING_HPP

#include <atomic>

#include "common_solving.hpp"
#include "light_branch.hpp"
#include "search_strategy.hpp"

namespace cpu3 {

using CPT      = CP<Itv>;
using IStore   = typename CPT::IStore;
using IProp    = typename CPT::IProp;
using LIStore  = typename CPT::LIStore;
using BasicAlloc = typename CPT::basic_allocator_type;
using StoreAlloc = typename IStore::allocator_type;   // store.snapshot() returns snapshot_type<StoreAlloc>
using value_t  = typename Itv::value_type;
using LB2      = typename Itv::lb_type::basic_type;   // lower-bound lattice LB: meet = max
using UB2      = typename Itv::ub_type::basic_type;   // upper-bound lattice UB: meet = min
using StrategiesType = SearchStrategies<BasicAlloc>;

/** The number of dive levels: 2^result subproblems. Derived from the RAW or_nodes
 *  (0 means 0), so a flagless run yields 0 and reproduces the sequential behaviour. */
inline int derive_subproblems_power(int explicit_power, size_t or_nodes, size_t factor) {
  // subproblems_power is an int and is used as a shift count: 1 << 31 and beyond is undefined
  // behaviour. This validates user input, so it reports on stderr.
  constexpr int max_power = 30;
  int p = explicit_power;
  if(p < 0) {
    p = 0;
    const size_t wanted = factor * or_nodes;
    while((size_t{1} << p) < wanted) {
      ++p;
      if(p > max_power) { break; }
    }
  }
  if(p > max_power) {
    fprintf(stderr, "%% ERROR: subproblems_power %d exceeds the maximum of %d.\n", p, max_power);
    exit(EXIT_FAILURE);
  }
  return p;
}

/** Which child the path for subproblem k takes at this dive level. */
inline size_t branch_index(size_t k, int remaining_depth) {
  return (k & (size_t{1} << remaining_depth)) >> remaining_depth;
}

/** The first subproblem index outside the subtree k is in. */
inline size_t skip_target(size_t k, int remaining_depth) {
  return ((k >> remaining_depth) + 1) << remaining_depth;
}

/** Whether k is the leftmost subproblem of its subtree (who owns the skip accounting). */
inline bool owns_skip_accounting(size_t k, int remaining_depth) {
  return (k & ((size_t{1} << remaining_depth) - 1)) == 0;
}

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all search threads. */
struct SharedProblem {
  // Not const: PIR::deduce_mask mutates the store through `sub` (pir.hpp:340 is non-const).
  // A multi-threaded variant moves this member into Worker: each search thread needs its own
  // PIR shell pointing at its own store, while the bytecodes stay shared through
  // battery::root_ptr (see the sharing path of PIR::init_bytecodes in pir.hpp:174-187).
  IProp& iprop;
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType& strategies;
  int   first_strategy;                // skip the EPS strategy: eps_var_order != "default" ? 1 : 0
  // = cp.minimize_obj_var.vid(); -1 means a satisfaction problem. The sentinel is the same
  // convention AVar already uses: AVar::vid() returns -1 for an untyped variable
  // (logic/ast.hpp:69-71), which is how a missing objective is encoded upstream. Holding a vid
  // rather than an AVar also matches VStore::project, which takes an `int`.
  int   obj_vid;

  SharedProblem(IProp& iprop, int num_vars, const StrategiesType& strategies,
                int first_strategy, int obj_vid)
   : iprop(iprop)
   , num_vars(num_vars)
   , num_constraints(iprop.num_deductions())
   , csr()
   , csr_offset(num_vars + 1, 0)
   , strategies(strategies)
   , first_strategy(first_strategy)
   , obj_vid(obj_vid)
  {
    // A constraint x = y op z depends on at most three distinct variables.
    // Standard CSR build: count, prefix-sum, scatter.
    auto for_each_dep = [&](int c, auto f) {
      auto bc = iprop.load_deduce(c);
      int vx = bc.x, vy = bc.y, vz = bc.z;
      f(vx);
      if(vy != vx) { f(vy); }
      if(vz != vx && vz != vy) { f(vz); }
    };
    // step 1: count the number of constraints depending on each variable x.
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ ++csr_offset[v + 1]; });
    }
    // step 2: prefix sum -> CSR row offsets.
    for(int v = 0; v < num_vars; ++v) {
      csr_offset[v + 1] += csr_offset[v];
    }
    // step3: setup csr[i], scatter constraint ids into csr vector.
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

/** Mutable state shared by every search thread. The bound and the subproblem counter are a
 *  pruning accelerator and an index allocator, never the source of truth: the answer still
 *  comes from each worker's own `best_bound` plus the final reduction over the workers.
 *
 *  `lala::UB` with `battery::atomic_memory` is deliberately not reused here, even though the
 *  GPU's grid-wide state is built that way. `atomic_memory` offers only load, store and
 *  exchange (`cuda-battery/include/battery/memory.hpp:146`), so `UB::meet`
 *  (`lala-interval/include/lala/ub.hpp:99-105`) is a read-modify-write that is not atomic and
 *  drops a better bound whenever two threads overlap in it. The GPU can afford that because
 *  its shared bound is declared to be an approximation
 *  (`barebones_dive_and_solve.hpp:418-420`); with at most a few dozen CPU threads a
 *  compare-and-swap loop costs nothing measurable and needs no such argument. */
struct SharedProgress {
  /** No bound has been published yet. This is the underlying value of `Itv::ub_type::top()`
   *  (`ub.hpp:40`: `top() == inf()`), so comparing against it means the same thing as the
   *  `is_top()` test the GPU applies to its own shared bound. */
  static constexpr value_t no_bound = Itv::ub_type::top().load();

  std::atomic<value_t> global_best_bound;
  std::atomic<size_t>  next_subproblem;
  std::atomic<bool>    stop;             // the only cooperative termination signal
  std::atomic<size_t>  solutions_found;  // satisfaction problems only: the -n limit is global

  /** `next_subproblem` starts at `num_workers` because worker `i` begins on subproblem `i`,
   *  as on the GPU (`barebones_dive_and_solve.hpp:157` `subproblem_idx = blockIdx.x` and
   *  `:445` `next_subproblem(num_blocks)`). */
  explicit SharedProgress(size_t num_workers)
   : global_best_bound(no_bound)
   , next_subproblem(num_workers)
   , stop(false)
   , solutions_found(0)
  {}

  /** Tighten the shared bound. \return true if this call improved it. */
  bool publish_bound(value_t v) {
    value_t current = global_best_bound.load();
    // A failed compare_exchange_weak refreshes `current` with what is actually stored, so the
    // loop re-tests whether `v` still improves on the bound another thread installed. The
    // default sequentially consistent ordering is kept: this runs once per improving
    // solution, never once per node.
    while(v < current) {
      if(global_best_bound.compare_exchange_weak(current, v)) { return true; }
    }
    return false;
  }

  /** Raise the counter to at least `target`. */
  void raise_next_subproblem(size_t target) {
    size_t current = next_subproblem.load();
    while(current < target) {
      if(next_subproblem.compare_exchange_weak(current, target)) { return; }
    }
  }

  /** \return the index to solve, or >= num_subproblems when the queue is drained. */
  size_t take_next_subproblem() {
    return next_subproblem.fetch_add(1);
  }

  /** Record one solution, where `limit` is `config.stop_after_n_solutions` and 0 means
   *  "enumerate everything". The counter stops at `limit` so that a run reports the same
   *  number of solutions as a sequential one rather than however many threads happened to be
   *  inside this call.
   *  \return true if this solution reaches the limit and the search must stop. Exactly one
   *  call ever returns true; the threads arriving afterwards stop on `stop`, which the caller
   *  that got the true sets. */
  bool count_solution(size_t limit) {
    if(limit == 0) {
      solutions_found.fetch_add(1);
      return false;
    }
    size_t current = solutions_found.load();
    while(current < limit) {
      if(solutions_found.compare_exchange_weak(current, current + 1)) {
        return current + 1 == limit;
      }
    }
    return false;
  }
};

/** Per-worker propagation queue. The CSR lives in SharedProblem; this only binds const
 *  references to it, so every worker gets an independent queue over one shared
 *  dependency graph. */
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
    if(!in_queue[c]) {
      in_queue[c] = 1;
      queue[tail] = c;
      tail = (tail + 1) % cap; ++count;
    }
  }
  int pop() {
    int c = queue[head];
    head = (head + 1) % cap;
    in_queue[c] = 0;
    --count;
    return c;
  }
  /** Enqueue every constraint that depends on variable `vid`. */
  void activate(int vid) {
    for(int k = csr_offset[vid]; k < csr_offset[vid + 1]; ++k) {
      push(csr[k]);
    }
  }
  void activate_all() {
    for(int c = 0; c < nconsts; ++c) {
      push(c);
    }
  }
  void reset() { while(count > 0) { pop(); } }
  bool empty() const  { return count == 0; }

  /** Drain the queue to a fixpoint. run(c) executes constraint c and must call activate()
   *  for every variable it changed. must_stop() allows an early exit (e.g. the store became
   *  bot), which can leave stale entries behind -- the caller clears them with reset() when
   *  backtracking. \return the number of pops. */
  template <class Run, class Stop>
  int fixpoint(const Run& run, const Stop& must_stop) {
    int iterations = 0;
    while(!empty() && !must_stop()) {
      run(pop());
      ++iterations;
    }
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
  // PLACEHOLDER VALUE at construction: the constructor below takes this snapshot
  // immediately, before the root node has been propagated, so it captures the unpropagated
  // domains rather than the real root. The real snapshot is taken in cpu_solve3's main
  // search loop, at most once, at the iteration where W.depth == 0, right after that
  // iteration's fixpoint and before the first branch is pushed. It has to be taken there and
  // not earlier: every later backtrack restores this snapshot without re-running any
  // propagator, which is sound only if the snapshot is itself already a propagation
  // fixpoint -- an unpropagated snapshot would let backtracking silently restore a domain
  // some propagator never got the chance to narrow.
  // Skipped entirely when the root store is already bot after that first fixpoint: the main
  // loop breaks immediately on that same iteration (depth == 0, is_leaf), so no backtrack
  // ever runs and this placeholder is never read.
  IStore::snapshot_type<StoreAlloc> root_snapshot;
  // The cursor values to restore on backtracking. Without subproblem splitting the root is
  // the whole tree, so these end up equal to their initial values -- the depth-0 capture in
  // cpu_solve3 assigns them every run, making that assignment dead today. The lines are kept
  // rather than special-cased because a future subproblem variant starts its root cursor
  // wherever the subproblem split left off, not at the strategy's initial position.
  int root_strategy;
  int root_next_var;

  // Search state
  battery::vector<LightBranch<Itv>> decisions;
  int depth;
  int current_strategy;
  int next_unassigned_var;

  // Propagation state
  WorklistQueue wl;

  // Branch-and-bound state
  bool    has_best;
  value_t best_bound;
  LIStore& best_store;

  // Statistics (owned by the worker so that several workers can run without sharing counters)
  Statistics<BasicAlloc> stats;

  Worker(const SharedProblem& P, IStore& store, LIStore& best_store)
   : store(store)
   , root_snapshot(store.snapshot(store.get_allocator()))
   , root_strategy(P.first_strategy), root_next_var(0)
   , decisions(64)
   , depth(0)
   , current_strategy(P.first_strategy), next_unassigned_var(0)
   , wl(P)
   , has_best(false), best_bound(0)
   , best_store(best_store)
   , stats()
  {}
};

/** How many variables a strategy covers.
 *  An empty `vars` is the existing convention meaning "this strategy applies to every
 *  variable in the store". */
inline int strategy_size(const SharedProblem& P, int s) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? P.num_vars : static_cast<int>(vars.size());
}

/** The variable number (vid) itself for "the (s, i)-th variable". Index semantics match dom_at.
 *  Division of labour: dom_at is for "comparing" during a scan; var_at is for
 *  "recording the decision / embedding" once a variable has been chosen.
 *  Declared first because dom_at is defined as a one-line composition of it: the two cannot
 *  disagree about which variable (s, i) denotes. */
inline int var_at(const SharedProblem& P, int s, int i) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? i : vars[i].vid();
}

/** The **dom**ain (interval) of "the (s, i)-th variable".
 *  Naming: dom = domain; at = located at position (strategy s, index i) -- not a depth,
 *  not a point in time.
 *  Index i carries two different meanings:
 *    - vars is non-empty -> i indexes that strategy's own variable list; the store position
 *      is vars[i].vid()
 *    - vars is empty -> by convention "applies to every variable"; i is directly the store's
 *      variable number
 *  Implemented as store[var_at(s, i)], so the two functions always agree on the variable. */
inline const Itv& dom_at(const SharedProblem& P, const Worker& W, int s, int i) {
  return W.store[var_at(P, s, i)];
}

/** The three conditions under which we may branch on this variable.
 *  This is the strict form (both sides must be bounded), not SplitStrategy's "only check
 *  the side the value order needs": the weaker check does not block non-termination --
 *  x in [0, +inf) with indomain_min would produce x=0/x>0 -> x=1/x>1 -> ... an infinite
 *  descent. */
inline bool is_splittable(const Itv& dom) {
  return dom.lb().load() != dom.ub().load()
      && !dom.lb().is_top() && !dom.ub().is_top();
}

/** Advance the cursor to the first unassigned (non-singleton) variable.
 *
 *  INVARIANT: a cursor may only advance because of a PERMANENT property.
 *    - singleton is permanent: a domain only narrows as the search descends, so a singleton
 *      never turns back into an interval. Advancing past it is safe.
 *    - unbounded is TEMPORARY: propagation may give the variable finite bounds later.
 *      Advancing past it would permanently abandon that variable on this path.
 *  Violating this loses solutions silently. Two known violations exist: one mixes
 *  "non-singleton" and "both bounds finite" into a single guard and then advances the cursor
 *  to the selected index (barebones_dive_and_solve.hpp:256, :300, :315); the other advances
 *  the strategy cursor because "this strategy currently has nothing splittable", which is
 *  equally temporary. The correct behaviour is SplitStrategy::move_to_next_unassigned_var
 *  (split_strategy.hpp:218-232).
 *
 *  Deliberately NOT named ..._branching: the cursor tracks the boundary of the assigned
 *  prefix, not the variable we will branch on. They differ for two independent reasons:
 *  (a) the variable it stops at may be unbounded and therefore unsplittable;
 *  (b) FIRST_FAIL and friends pick some other variable in [cursor, n).
 */
inline void move_cursor_to_next_unassigned(const SharedProblem& P, Worker& W) {
  while(W.current_strategy < static_cast<int>(P.strategies.size())) {
    int n = strategy_size(P, W.current_strategy);
    while(W.next_unassigned_var < n) {
      const Itv& dom = dom_at(P, W, W.current_strategy, W.next_unassigned_var);
      if(dom.lb().load() != dom.ub().load()) {
        return;
      }   // non-singleton -> stop
      W.next_unassigned_var++;
    }
    // Every variable in this strategy is a singleton -- only then move to the next one.
    // Resetting to 0 is not going backwards -- the index space just changed underneath it.
    W.current_strategy++;
    W.next_unassigned_var = 0;
  }
}

enum class SelectResult {
  SPLIT,
  ALL_ASSIGNED,
  NO_SPLITTABLE
};

/** A fold-left tournament: pick the variable in [from, n) with the best key, ties broken by
 *  the smallest index.
 *
 *  The key does two things at once:
 *    (1) extracts the value being compared (width / upper bound / lower bound)
 *    (2) encodes the comparison direction through its return type (UB2 or LB2) -- UB's
 *        meet is min, LB's meet is max.
 *  So all four variable orders share this one loop; only the lambda passed in differs.
 *
 *  The single line `best.meet(challenger)` both "updates the best value" and "answers
 *  whether to switch index": it only returns true on a STRICT improvement
 *  (ub.hpp:99-105 and lb.hpp:98-104 in lala-interval), so on a tie best_i is left unchanged -- tie-breaking is
 *  "smallest index", matching SplitStrategy. */
template <class KeyFn>
bool pick_best_by_key(const SharedProblem& P, const Worker& W, int s, int from,
                      KeyFn key, int& out)
{
  int n = strategy_size(P, s);
  int best_i = -1;
  decltype(key(std::declval<const Itv&>())) best;
  for(int i = from; i < n; ++i) {
    const Itv& dom = dom_at(P, W, s, i);
    if(!is_splittable(dom)) {
      continue;
    }
    if(best_i == -1) {
      best = key(dom);
      best_i = i;
    }
    else if(best.meet(key(dom))) {
      best_i = i;
    }
  }
  if(best_i == -1) { return false; }
  out = var_at(P, s, best_i);
  return true;
}

/** Starting from strategy s, index from, pick one splittable variable following that
 *  strategy's variable order.
 *  READ-ONLY: Worker is declared const, so the compiler guarantees this never touches the
 *  cursor. */
inline bool pick_by_order(const SharedProblem& P, const Worker& W, int s, int from, int& out) {
  const auto& strat = P.strategies[s];
  switch(strat.var_order) {
    // INPUT_ORDER / RANDOM want the "first" splittable variable, so they leave as soon as
    // one is found. RANDOM follows the same path because randomisation already happened
    // once, during preprocess, when shuffle_random_strategies shuffled vars
    // (search_strategy.hpp:165-178).
    case VariableOrder::INPUT_ORDER:
    case VariableOrder::RANDOM: {
      int n = strategy_size(P, s);
      for(int i = from; i < n; ++i) {
        if(is_splittable(dom_at(P, W, s, i))) {
          out = var_at(P, s, i);
          return true;
        }
      }
      return false;
    }
    case VariableOrder::FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.ub().load() - dom.lb().load()); }, out);
    case VariableOrder::ANTI_FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().load() - dom.lb().load()); }, out);
    case VariableOrder::LARGEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().load()); }, out);
    case VariableOrder::SMALLEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.lb().load()); }, out);
    default:
      assert(false);
      return false;
  }
}

/** Called once per node by the main loop's step III.
 *  (1) advances the cursor and is the only place that moves it FORWARD; the backtrack step
 *      in cpu_solve3 (step IV below) additionally resets it wholesale to the root position,
 *      which is conservative and can never skip a variable.
 *  (2) is a read-only scan that never touches either cursor, so when nothing splittable is
 *      found the next node re-scans from the same position -- propagation may have bounded
 *      the blocking variable by then. */
inline SelectResult select_branching_var(const SharedProblem& P, Worker& W,
                                  int& out, ValueOrder& vo)
{
  move_cursor_to_next_unassigned(P, W);
  if(W.current_strategy >= static_cast<int>(P.strategies.size())) {
    return SelectResult::ALL_ASSIGNED;
  }
  for(int s = W.current_strategy; s < static_cast<int>(P.strategies.size()); ++s) {
    int from = (s == W.current_strategy) ? W.next_unassigned_var : 0;
    if(pick_by_order(P, W, s, from, out)) {
      vo = P.strategies[s].val_order;
      return SelectResult::SPLIT;
    }
  }
  return SelectResult::NO_SPLITTABLE;
}

/** Push a branching decision onto the decisions stack.
 *  The four value-order formulas are transcribed to match barebones::push_decision
 *  (barebones_dive_and_solve.hpp:353-392), which is already proven equivalent to
 *  SplitStrategy::make_branch (split_strategy.hpp:265-298, dispatched from :429-437).
 *  Pure arithmetic, zero heap allocation -- contrast SplitStrategy, which builds a TFormula
 *  and runs the formula interpreter twice per node. */
inline void push_decision(Worker& W, int x, ValueOrder vo) {
  if(W.depth == static_cast<int>(W.decisions.size())) {
    W.decisions.resize(W.decisions.size() * 2);
  }
  auto& b = W.decisions[W.depth];
  b.var = x;
  b.current_idx = -1;

  const Itv& dom = W.store.project(x);
  value_t l = dom.lb().load(), u = dom.ub().load();
  assert(l != u);                               // guaranteed by is_splittable

  switch(vo) {
    case ValueOrder::MIN:
      b.children[0] = Itv(l);
      b.children[1] = Itv(l + value_t{1}, dom.ub());
      break;
    case ValueOrder::MAX:
      b.children[0] = Itv(u);
      b.children[1] = Itv(dom.lb(), u - value_t{1});
      break;
    case ValueOrder::SPLIT: {
      // Written as l+(u-l)/2 rather than (l+u)/2 to avoid overflow.
      // Identical to SplitStrategy's median().lb() = l + fdiv(u-l, 2), since u >= l implies
      // u-l >= 0.
      value_t mid = l + (u - l) / value_t{2};
      b.children[0] = Itv(dom.lb(), mid);
      b.children[1] = Itv(mid + value_t{1}, dom.ub());
      break;
    }
    case ValueOrder::REVERSE_SPLIT: {
      value_t mid = l + (u - l) / value_t{2};
      b.children[0] = Itv(mid + value_t{1}, dom.ub());
      b.children[1] = Itv(dom.lb(), mid);
      break;
    }
    default:
      // MEDIAN does not apply to the interval domain. Unreachable today -- it only arrives
      // through an EPS-generated strategy, and cpu3 always skips the EPS strategy (see
      // SharedProblem::first_strategy) -- but assert(false) alone compiles to nothing under
      // NDEBUG, which is how release builds run. Without a guard that still fires there,
      // execution would fall through leaving b.children[] holding whatever this decisions[]
      // slot held from an earlier, unrelated node, and that stale domain would get embedded
      // as if it were this split's outcome: a silently wrong answer rather than a crash.
      // Fail loudly in every build instead.
      assert(false);
      printf("%% ERROR: push_decision received ValueOrder::MEDIAN, which the interval domain "
             "does not support.\n");
      exit(EXIT_FAILURE);
  }

  // ropes[k] answers "if child k turns out to be a leaf, what should W.depth become".
  // W.depth == k means k decisions have been made, i.e. we stand at tree depth k;
  // decisions[i] is the decision made at tree depth i and its children sit at depth i+1.
  // ropes[0]: the left child is done but the right one still needs exploring, and both sit
  //           at the same depth, hence depth+1.
  // ropes[1]: the right child being a leaf means this decision is exhausted, which is the
  //           same situation as "the parent's current subtree is exhausted" -- and the parent
  //           already answered that question when it was pushed, so we inherit its answer.
  //           This is valid because every ancestor's current_idx stays constant for as long
  //           as this node lives: a parent only advances its current_idx when we backtrack
  //           to it, and by then this node is dead.
  b.ropes[0] = W.depth + 1;
  b.ropes[1] = W.depth > 0
             ? W.decisions[W.depth - 1].ropes[W.decisions[W.depth - 1].current_idx]
             : -1;                              // the root decision is exhausted -> whole tree done
  ++W.depth;
}

/** Record one solution. \return true means the search should stop early
 *  (stop_after_n_solutions). Replaces the CP::on_solution_node() that Turbo 1.3 removed;
 *  the four steps below mirror what it did, with one difference in order: 1.2 printed and
 *  then incremented `stats.solutions`, whereas this increments and then prints. The output is
 *  identical: CP::print_solution(const BestStore&) (common_solving.hpp:804-805) calls
 *  solver_output.print_solution(env, best_store, *simplifier), which never references `stats`
 *  or `solutions`, and stats.print_mzn_separator() (statistics.hpp:390-392), whose whole body
 *  is printf("----------\n"). Neither can observe the counter, and its only other reader, the
 *  early-stop check, comes after both steps in either order.
 *
 *  Using lb(obj) is correct for both ways a leaf can turn out to be entirely a solution:
 *    - at ALL_ASSIGNED, obj is a singleton, so lb == ub
 *    - at a NO_SPLITTABLE rescue, every propagator is entailed, so the whole box is a
 *      solution and lb(obj) is the best value within it (the rescue branch in
 *      cpu_solve3's main loop takes this path) */
inline bool record_solution(const SharedProblem& P, Worker& W, CPT& cp,
                            const std::chrono::steady_clock::time_point& start) {
  if(P.obj_vid >= 0) {
    value_t v = W.store.project(P.obj_vid).lb().load();
    if(W.has_best && v >= W.best_bound) { return false; }
    W.best_bound = v;
    W.has_best = true;
    W.stats.timers.update_timer(Timer::LATEST_BEST_OBJ_FOUND, start);
  }
  W.store.extract(W.best_store);      // vstore.hpp:373-378 -- copies the whole data array and marks it non-bot
  ++W.stats.solutions;
  if(cp.is_printing_intermediate_sol()) { cp.print_solution(W.best_store); }
  // Satisfaction only: an optimization run keeps going until the tree is exhausted.
  if(P.obj_vid < 0 && cp.config.stop_after_n_solutions != 0
     && W.stats.solutions >= cp.config.stop_after_n_solutions) {
    W.stats.exhaustive = false;
    return true;
  }
  return false;
}

/** Whether every propagator is currently entailed. O(C).
 *  cpu_solve2 pays a strictly larger test at every node: SearchTree::is_extractable
 *  delegates to PIR::is_extractable (pir.hpp:399-409), an O(C) ask loop followed by
 *  VStore's O(V) singleton check. Here the O(C) scan runs only on the rescue path. */
inline bool all_entailed(const SharedProblem& P, const Worker& W) {
  for(int i = 0; i < P.num_constraints; ++i) {
    if(!P.iprop.ask(i)) { return false; }
  }
  return true;
}

/** Pin every non-singleton variable to a finite representative value.
 *  Only sound when every propagator is entailed: the constraints then hold over the whole
 *  remaining box, so any point inside it is a solution and one may be picked freely.
 *  The representative is the finite side of the domain -- lb when it is finite, otherwise
 *  ub, and 0 when the variable is free in both directions, which every such domain contains.
 *  Narrowing the store here is safe because the caller turns this node into a leaf, and the
 *  backtrack step restores the store from the root snapshot before anything else reads it. */
inline void materialize_free_vars(const SharedProblem& P, Worker& W) {
  for(int i = 0; i < P.num_vars; ++i) {
    const Itv& dom = W.store.project(i);
    if(dom.lb().load() == dom.ub().load()) { continue; }   // already a singleton
    value_t v = !dom.lb().is_top() ? dom.lb().load()
              : !dom.ub().is_top() ? dom.ub().load()
              : value_t{0};
    W.store.embed(i, Itv(v));                                // Interval(value_type) is [v, v]
  }
}

/** Exhaustively search the subtree rooted at the worker's current store. */
inline void solve_subproblem(const SharedProblem& P, Worker& W, CPT& cp,
                             const std::chrono::steady_clock::time_point& start) {
  auto run = [&](int c) {
    auto bc  = P.iprop.load_deduce(c);
    int mask = P.iprop.deduce_mask(bc);
    if(mask & 0b100) { W.wl.activate(bc.x); }
    if(mask & 0b010) { W.wl.activate(bc.y); }
    if(mask & 0b001) { W.wl.activate(bc.z); }
  };

  // Repeatedly propagate to a fixpoint, pick a branching variable, and descend into a
  // child; when a leaf is reached (a full assignment, a failed store, or nothing left to
  // branch on), backtrack to the next unexplored sibling by restoring the root snapshot and
  // replaying the decisions still on the path, until the whole tree has been explored.
  while(true) {
    if(must_quit(cp) || !check_timeout(cp, start)) {
      break;
    }

    // -- I. Apply the current best bound --
    // The embed call doubles as the if-condition: it is itself the act of applying the
    // bound, and its return value decides whether to activate.
    // On a left branch the bound was already inherited from the parent -> embed returns
    // false -> no activate (skips propagation that would find nothing new).
    // After a backtrack, restore widens obj back to its root value -> embed returns true ->
    // activate -> the bound's consequences get re-propagated.
    // This replaces SearchTree::deduce_root's approach of folding the bound into the root
    // and re-taking an unpropagated snapshot of it -- and is why root_snapshot here is
    // always a fixpoint.
    if(P.obj_vid >= 0 && W.has_best) {
      if(W.store.embed(P.obj_vid,
           Itv(Itv::lb_type::top(), Itv::ub_type(W.best_bound - cpu3::value_t{1})))) {
        W.wl.activate(P.obj_vid);   // bound-driven activate: re-propagate the strengthened objective
      }
    }

    // -- II. Propagate to a fixpoint --
    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    // -- III. Analyze the node, then branch --
    // The four statements below are a local version of the CP::on_node() Turbo 1.3 removed.
    W.stats.nodes++;
    W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
    bool stop_now = (W.stats.nodes >= cp.config.stop_after_n_nodes);
    if(stop_now) {
      W.stats.exhaustive = false;
    }

    bool is_leaf;
    if(W.store.is_bot()) {
      W.stats.fails++;
      is_leaf = true;
    }
    else {
      if(W.depth == 0) {                    // exactly once: take the fixpoint snapshot
        W.root_snapshot = W.store.snapshot(W.store.get_allocator());
        W.root_strategy = W.current_strategy;
        W.root_next_var = W.next_unassigned_var;
      }
      int x = -1;  ValueOrder vo;
      auto r = cpu3::select_branching_var(P, W, x, vo);
      if(r == cpu3::SelectResult::SPLIT) {
        cpu3::push_decision(W, x, vo);
        auto& b = W.decisions[W.depth - 1];
        if(cp.config.verbose_solving >= 3) {
          const Itv& d0 = W.store.project(b.var);
          printf("%% D%d split v%d [%lld..%lld] -> L[%lld..%lld] R[%lld..%lld]\n",
            W.depth - 1, b.var,
            (long long)d0.lb().load(), (long long)d0.ub().load(),
            (long long)b.children[0].lb().load(), (long long)b.children[0].ub().load(),
            (long long)b.children[1].lb().load(), (long long)b.children[1].ub().load());
        }
        // decision-driven activate; run() above is the propagation-driven one
        if(W.store.embed(b.var, b.next())) {
          W.wl.activate(b.var);
        }
        is_leaf = false;
      }
      else if(r == cpu3::SelectResult::ALL_ASSIGNED) {
        // Every variable is a singleton: this leaf is a solution.
        // No entailment check is needed to reach that conclusion, unlike the NO_SPLITTABLE
        // rescue below (see all_entailed) -- the argument is sound only because
        // propagators here are in TNF: every constraint is x = y <op> z, so at a
        // propagation fixpoint where x, y and z are all singletons, a constraint that
        // disagreed with the values it was given would already have emptied a domain and
        // driven the store to bot, rather than leaving it looking like a solution. This
        // shortcut would silently print a non-solution on a backend that is not fully
        // ternarized, or behind a propagator weaker than "meet the computed value".
        // It also relies on the LAST search strategy covering every variable: common_solving.hpp
        // calls push_default_strategy() unconditionally at the end of interpret(), and an empty
        // variable list means "all variables". If that ever becomes conditional, this branch
        // prints non-solutions with no error.
        is_leaf = true;
        stop_now |= cpu3::record_solution(P, W, cp, start);
      }
      else {
        // NO_SPLITTABLE: an unbounded variable blocks every remaining strategy.
        is_leaf = true;
        // This subtree gets abandoned rather than searched -- at best a single point is
        // reported in place of a whole box. Neither "all solutions enumerated" nor "optimum
        // proven" holds any more, so the result must not be reported as exhaustive.
        // Without this line the final separator claims =====UNSATISFIABLE===== for a
        // satisfiable instance, or ========== for an unproven optimum.
        W.stats.exhaustive = false;
        if(P.obj_vid >= 0 && W.store.project(P.obj_vid).lb().is_top()) {
          // This is an optimization problem (turbo normalizes maximization into a
          // minimization objective, so an infinite lower bound is the only case to check)
          // and the objective itself has no finite lower bound within this box: there is no
          // best point to single out here. Materializing one anyway would pin the objective
          // to the only finite side available -- its current upper bound -- and report that
          // worst-within-the-box value as if it were a solution; the bound-tightening step
          // would then keep re-entering this same unbounded box under a strictly stronger
          // bound, without ever converging. Give up on this subtree instead of rescuing it.
          if(cp.config.verbose_solving >= 1) {
            printf("%% WARNING: objective has no finite lower bound, "
                   "search is not exhaustive\n");
          }
        }
        else if(cpu3::all_entailed(P, W)) {
          // Every propagator holds over the whole remaining box, so any point in it is a
          // solution. Pin the free variables to one such point so that what gets printed is
          // a concrete assignment rather than an unbounded interval: the printer emits
          // lb() per variable (solver_output.hpp:105, sort.hpp:92), which would otherwise
          // render an unbounded lower bound as the top symbol.
          cpu3::materialize_free_vars(P, W);
          stop_now |= cpu3::record_solution(P, W, cp, start);
        }
        else if(cp.config.verbose_solving >= 1) {
          printf("%% WARNING: infinite element detected during branching, "
                 "search is not exhaustive\n");
        }
      }
    }
    if(stop_now) { break; }

    // -- IV. Backtrack --
    if(is_leaf) {
      if(W.depth == 0) {
        break;
      } // the root is itself a leaf -- search complete
      auto& last = W.decisions[W.depth - 1];
      int next_depth = last.ropes[last.current_idx];
      if(next_depth == -1) {
        break;
      } // the whole tree has been searched
      W.depth = next_depth;

      W.wl.reset();                         // an is_bot early exit can leave stale entries behind
      // Restoring widens domains back to the root. Widened variables need no activation:
      // root_snapshot is a propagation fixpoint, so every constraint is already satisfied
      // there. Only the replayed decisions narrow anything, so only they are activated.
      W.store.restore(W.root_snapshot);
      W.current_strategy    = W.root_strategy;
      W.next_unassigned_var = W.root_next_var;

      // Ancestors use current() (read in place); the deepest level uses next() (advances
      // current_idx). These cannot be merged: using current() everywhere would re-apply the
      // left branch and loop forever, and using next() everywhere would advance the
      // ancestors' current_idx and corrupt the decision path.
      for(int i = 0; i < W.depth - 1; ++i) {
        if(W.store.embed(W.decisions[i].var, W.decisions[i].current())) {
          W.wl.activate(W.decisions[i].var);                // decision-driven activate: replaying an ancestor
        }
      }
      auto& b = W.decisions[W.depth - 1];
      if(W.store.embed(b.var, b.next())) {
        W.wl.activate(b.var);                               // decision-driven activate: the new sibling branch
      }
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
}

/** Fold one worker's statistics into `cp.stats`. Call once per worker.
 *  Statistics::meet adds every timer, which is right for FIXPOINT and SEARCH (total CPU time
 *  over all workers) but wrong for OVERALL (it would become N times the wall-clock time) and
 *  for LATEST_BEST_OBJ_FOUND. A worker never writes OVERALL, so its slot stays 0 and the sum
 *  is unaffected; LATEST_BEST_OBJ_FOUND is replaced by the earliest time among
 *  the workers that found a solution (as barebones_dive_and_solve.hpp:1045 does). */
inline void merge_worker_stats(CPT& cp, Worker& W) {
  bool had_solution = cp.stats.solutions > 0;
  int64_t before = cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  int64_t worker = W.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  cp.stats.meet(W.stats);
  int64_t best = before;
  if(W.stats.solutions > 0 && (!had_solution || worker < before)) { best = worker; }
  cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND) = best;
}

/** Set the statistics that belong to the whole run. Call once, after every worker has been
 *  merged. */
inline void finalize_stats(CPT& cp, const std::chrono::steady_clock::time_point& start,
                           size_t num_workers, size_t num_subproblems) {
  cp.stats.timers.update_timer(Timer::OVERALL, start);
  cp.stats.num_blocks = static_cast<int>(num_workers);
  cp.stats.eps_num_subproblems = num_subproblems;
}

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
    cp.strategies,
    // Skip the EPS strategy. When -eps_var_order is given, push_eps_strategy inserts it at
    // index 0 with an empty variable list (search_strategy.hpp:153-161), and an empty list
    // means "every variable" -- so it would impose its own order on the whole tree in place
    // of the search annotations the model declared. It exists to carve out subproblems for
    // parallel search, which a sequential solver has no use for.
    cp.config.eps_var_order != "default" ? 1 : 0,
    cp.objective.is_satisfaction() ? -1 : cp.minimize_obj_var.vid());
  cpu3::Worker W(P, *cp.store, *cp.best);

  W.wl.activate_all();
  W.depth = 0;
  W.current_strategy    = P.first_strategy;
  W.next_unassigned_var = 0;
  W.has_best = false;

  block_signal_ctrlc();
  cpu3::solve_subproblem(P, W, cp, start);
  cpu3::merge_worker_stats(cp, W);
  cpu3::finalize_stats(cp, start, 1, 1);
  cp.print_final_solution();
  cp.print_mzn_statistics();
}

#endif

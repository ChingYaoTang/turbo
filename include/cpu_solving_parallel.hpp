// Copyright 2026 Ching-Yao Tang
//
// Sequential CPU solver, selected with -arch cpu3.
//
// Unlike -arch cpu and -arch cpu2, the depth-first search and the branch-and-bound loop
// are written directly against VStore and PIR rather than composed from the SearchTree, BAB and SplitStrategy abstract domains. 
// Propagation is change-driven: a worklist re-runs only the constraints whose variables changed, 
// and the search seeds it from the branching decisions themselves instead of recording which domains a backtrack touched.
//
// Solver state is split by write ownership: 
// SharedProblem is built once and then read only, 
// Worker holds everything one search thread mutates, 
// so a multi-threaded variant can reuse the search loop with only the entry point rewritten.

#ifndef TURBO_CPU_SOLVING_PARALLEL_HPP
#define TURBO_CPU_SOLVING_PARALLEL_HPP

#include "common_solving.hpp"
#include "lala/light_branch.hpp"

// Like cpu_solve2 (cpu_solving.hpp:50-132), everything below reaches into PIR-only APIs --
// load_deduce returning a bytecode, deduce_mask -- that PC does not provide, so this whole
// unit only compiles against the PIR backend.
#ifndef TURBO_IPC_ABSTRACT_DOMAIN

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

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all search threads. */
struct SharedProblem {
  // Not const: PIR::deduce_mask mutates the store through `sub` (pir.hpp:745 is non-const).
  // A multi-threaded variant moves this member into Worker: each search thread needs its own
  // PIR shell pointing at its own store, while the bytecodes stay shared through
  // battery::root_ptr (see the enable_sharing path in pir.hpp:192-200).
  IProp& iprop;
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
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

/** How many variables a strategy covers.
 *  An empty `vars` is the existing convention meaning "this strategy applies to every
 *  variable in the store". */
inline int strategy_size(const SharedProblem& P, int s) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? P.num_vars : static_cast<int>(vars.size());
}

/** The **dom**ain (interval) of "the (s, i)-th variable".
 *  Naming: dom = domain; at = located at position (strategy s, index i) -- not a depth,
 *  not a point in time.
 *  Index i carries two different meanings:
 *    - vars is non-empty -> i indexes that strategy's own variable list; the store position
 *      is vars[i].vid()
 *    - vars is empty -> by convention "applies to every variable"; i is directly the store's
 *      variable number */
inline const Itv& dom_at(const SharedProblem& P, const Worker& W, int s, int i) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? W.store[i] : W.store[vars[i].vid()];
}

/** The AVar itself for "the (s, i)-th variable". Index semantics match dom_at.
 *  Division of labour: dom_at is for "comparing" during a scan; var_at is for
 *  "recording the decision / embedding" once a variable has been chosen. */
inline AVar var_at(const SharedProblem& P, int s, int i) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? AVar{P.var_aty, i} : vars[i];
}

/** The three conditions under which we may branch on this variable.
 *  This is the strict form (both sides must be bounded), not SplitStrategy's "only check
 *  the side the value order needs": the weaker check does not block non-termination --
 *  x in [0, +inf) with indomain_min would produce x=0/x>0 -> x=1/x>1 -> ... an infinite
 *  descent. */
inline bool is_splittable(const Itv& dom) {
  return dom.lb().value() != dom.ub().value()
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
 *  to the selected index (barebones_dive_and_solve.hpp:258, :302, :317); the other advances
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
      if(dom.lb().value() != dom.ub().value()) {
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
 *    (2) encodes the comparison direction through its return type (UB2 or LB2) -- ZUB's
 *        meet is min, ZLB's meet is max.
 *  So all four variable orders share this one loop; only the lambda passed in differs.
 *
 *  The single line `best.meet(challenger)` both "updates the best value" and "answers
 *  whether to switch index": it only returns true on a STRICT improvement
 *  (arith_bound.hpp:247-255), so on a tie best_i is left unchanged -- tie-breaking is
 *  "smallest index", matching SplitStrategy. */
template <class KeyFn>
bool pick_best_by_key(const SharedProblem& P, const Worker& W, int s, int from,
                      KeyFn key, AVar& out)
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
inline bool pick_by_order(const SharedProblem& P, const Worker& W, int s, int from, AVar& out) {
  const auto& strat = P.strategies[s];
  switch(strat.var_order) {
    // INPUT_ORDER / RANDOM want the "first" splittable variable, so they leave as soon as
    // one is found. RANDOM follows the same path because randomisation already happened
    // once, during preprocess, when shuffle_random_strategies shuffled vars
    // (split_strategy.hpp:468-481).
    case lala::VariableOrder::INPUT_ORDER:
    case lala::VariableOrder::RANDOM: {
      int n = strategy_size(P, s);
      for(int i = from; i < n; ++i) {
        if(is_splittable(dom_at(P, W, s, i))) {
          out = var_at(P, s, i);
          return true;
        }
      }
      return false;
    }
    case lala::VariableOrder::FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.ub().value() - dom.lb().value()); }, out);
    case lala::VariableOrder::ANTI_FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().value() - dom.lb().value()); }, out);
    case lala::VariableOrder::LARGEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().value()); }, out);
    case lala::VariableOrder::SMALLEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.lb().value()); }, out);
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
                                  AVar& out, lala::ValueOrder& vo)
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
 *  (barebones_dive_and_solve.hpp:355-394), which is already proven equivalent to
 *  SplitStrategy::make_branch (split_strategy.hpp:266-289, dispatched from :423-437).
 *  Pure arithmetic, zero heap allocation -- contrast SplitStrategy, which builds a TFormula
 *  and runs the formula interpreter twice per node. */
inline void push_decision(Worker& W, AVar x, lala::ValueOrder vo) {
  if(W.depth == static_cast<int>(W.decisions.size())) {
    W.decisions.resize(W.decisions.size() * 2);
  }
  auto& b = W.decisions[W.depth];
  b.var = x;
  b.current_idx = -1;

  const Itv& dom = W.store.project(x);
  value_t l = dom.lb().value(), u = dom.ub().value();
  assert(l != u);                               // guaranteed by is_splittable

  switch(vo) {
    case lala::ValueOrder::MIN:
      b.children[0] = Itv(l);
      b.children[1] = Itv(l + value_t{1}, dom.ub());
      break;
    case lala::ValueOrder::MAX:
      b.children[0] = Itv(u);
      b.children[1] = Itv(dom.lb(), u - value_t{1});
      break;
    case lala::ValueOrder::SPLIT: {
      // Written as l+(u-l)/2 rather than (l+u)/2 to avoid overflow.
      // Identical to SplitStrategy's median().lb() = l + fdiv(u-l, 2), since u >= l implies
      // u-l >= 0.
      value_t mid = l + (u - l) / value_t{2};
      b.children[0] = Itv(dom.lb(), mid);
      b.children[1] = Itv(mid + value_t{1}, dom.ub());
      break;
    }
    case lala::ValueOrder::REVERSE_SPLIT: {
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
 *  (stop_after_n_solutions).
 *  Using lb(obj) is correct for both ways a leaf can turn out to be entirely a solution:
 *    - at ALL_ASSIGNED, obj is a singleton, so lb == ub
 *    - at a NO_SPLITTABLE rescue, every propagator is entailed, so the whole box is a
 *      solution and lb(obj) is the best value within it (the rescue branch in
 *      cpu_solve3's main loop takes this path)
 *  The output itself is reused directly from cp.on_solution_node() (common_solving.hpp:
 *  869-874), which already handles the MiniZinc output format, restoring the variables the
 *  simplifier eliminated, and stop_after_n_solutions. */
inline bool record_solution(const SharedProblem& P, Worker& W, CPT& cp) {
  if(!P.obj_var.is_untyped()) {
    value_t v = W.store.project(P.obj_var).lb().value();
    if(W.has_best && v >= W.best_bound) {
      return false;
    }
    W.best_bound = v;
    W.has_best = true;
  }
  W.store.extract(W.best_store);      // vstore.hpp:542 -- copies the whole data array and marks it non-bot
  return cp.on_solution_node();
}

/** Whether every propagator is currently entailed. O(C).
 *  cpu_solve2 pays a strictly larger test at every node: SearchTree::is_extractable
 *  delegates to PIR::is_extractable (pir.hpp:899-909), an O(C) ask loop followed by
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
    AVar x{P.var_aty, i};
    const Itv& dom = W.store.project(x);
    if(dom.lb().value() == dom.ub().value()) { continue; }   // already a singleton
    value_t v = !dom.lb().is_top() ? dom.lb().value()
              : !dom.ub().is_top() ? dom.ub().value()
              : value_t{0};
    W.store.embed(x, Itv(v));                                // Interval(value_type) is [v, v]
  }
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
    cp.split->strategies_(),
    // Skip the EPS strategy. When -eps_var_order is given, push_eps_strategy inserts it at
    // index 0 with an empty variable list (split_strategy.hpp:450-457), and an empty list
    // means "every variable" -- so it would impose its own order on the whole tree in place
    // of the search annotations the model declared. It exists to carve out subproblems for
    // parallel search, which a sequential solver has no use for.
    cp.config.eps_var_order != "default" ? 1 : 0,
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

  // Repeatedly propagate to a fixpoint, pick a branching variable, and descend into a
  // child; when a leaf is reached (a full assignment, a failed store, or nothing left to
  // branch on), backtrack to the next unexplored sibling by restoring the root snapshot and
  // replaying the decisions still on the path, until the whole tree has been explored.
  W.wl.activate_all();
  W.depth = 0;
  W.current_strategy    = P.first_strategy;
  W.next_unassigned_var = 0;
  W.has_best = false;

  block_signal_ctrlc();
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
    if(!P.obj_var.is_untyped() && W.has_best) {
      if(W.store.embed(P.obj_var, Itv(Itv::LB::top(), Itv::UB(W.best_bound - cpu3::value_t{1})))) {
        W.wl.activate(P.obj_var.vid());   // bound-driven activate: re-propagate the strengthened objective
      }
    }

    // -- II. Propagate to a fixpoint --
    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    // -- III. Analyze the node, then branch --
    W.stats.nodes++;                                        // a local version of on_node()'s four lines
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
      AVar x;  lala::ValueOrder vo;
      auto r = cpu3::select_branching_var(P, W, x, vo);
      if(r == cpu3::SelectResult::SPLIT) {
        cpu3::push_decision(W, x, vo);
        auto& b = W.decisions[W.depth - 1];
        if(cp.config.verbose_solving >= 3) {
          const Itv& d0 = W.store.project(b.var);
          printf("%% D%d split v%d [%lld..%lld] -> L[%lld..%lld] R[%lld..%lld]\n",
            W.depth - 1, b.var.vid(),
            (long long)d0.lb().value(), (long long)d0.ub().value(),
            (long long)b.children[0].lb().value(), (long long)b.children[0].ub().value(),
            (long long)b.children[1].lb().value(), (long long)b.children[1].ub().value());
        }
        // decision-driven activate; run() above is the propagation-driven one
        if(W.store.embed(b.var, b.next())) {
          W.wl.activate(b.var.vid());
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
        is_leaf = true;
        stop_now |= cpu3::record_solution(P, W, cp);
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
        if(!P.obj_var.is_untyped() && W.store.project(P.obj_var).lb().is_top()) {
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
          // lb() per variable (solver_output.hpp:107, sort.hpp:92), which would otherwise
          // render an unbounded lower bound as the top symbol.
          cpu3::materialize_free_vars(P, W);
          stop_now |= cpu3::record_solution(P, W, cp);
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
          W.wl.activate(W.decisions[i].var.vid());          // decision-driven activate: replaying an ancestor
        }
      }
      auto& b = W.decisions[W.depth - 1];
      if(W.store.embed(b.var, b.next())) {
        W.wl.activate(b.var.vid());                         // decision-driven activate: the new sibling branch
      }
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
  cp.print_final_solution();
  cp.print_mzn_statistics();
}

#else
void cpu_solve3(const Configuration<battery::standard_allocator>& config) {
  printf("%% ERROR: -arch cpu3 requires the PIR backend (build without TURBO_IPC_ABSTRACT_DOMAIN).\n");
}
#endif

#endif

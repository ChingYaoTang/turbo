// Copyright 2023 Pierre Talbot

#ifndef TURBO_CPU_SOLVING_HPP
#define TURBO_CPU_SOLVING_HPP

#include "common_solving.hpp"

void cpu_solve(const Configuration<battery::standard_allocator>& config) {
  auto start = std::chrono::steady_clock::now();

  CP<Itv> cp(config);
  cp.config.or_nodes = 1;
  cp.preprocess();
  if(cp.iprop->is_bot()) {
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }

  FixpointSubsetCPU<GaussSeidelIteration> fp_engine(cp.iprop->num_deductions());
  local::B has_changed = true;
  block_signal_ctrlc();
  while(!must_quit(cp) && check_timeout(cp, start) && has_changed) {
    has_changed = false;
    auto start2 = cp.stats.start_timer_host();
    cp.stats.fixpoint_iterations += fp_engine.fixpoint([&](int i) { return cp.iprop->deduce(i); });
    start2 = cp.stats.stop_timer(Timer::FIXPOINT, start2);
    bool must_prune = cp.on_node();
    if(cp.iprop->is_bot()) {
      cp.on_failed_node();
      fp_engine.reset();
    }
    else {
      fp_engine.select([&](int i) { return !cp.iprop->ask(i); });
      cp.stats.stop_timer(Timer::SELECT_FP_FUNCTIONS, start2);
      if(fp_engine.num_active() == 0 && cp.search_tree->template is_extractable<AtomicExtraction>()) {
        has_changed |= cp.bab->deduce();
        must_prune |= cp.on_solution_node();
        fp_engine.reset();
      }
    }
    has_changed |= cp.search_tree->deduce();
    cp.stats.stop_timer(Timer::SEARCH, start2);
    if(must_prune) { break; }
  }
  cp.print_final_solution();
  cp.print_mzn_statistics();
}

#ifndef TURBO_IPC_ABSTRACT_DOMAIN
void cpu_solve2(const Configuration<battery::standard_allocator>& config) {
  std::cout << "% Solver: cpu_solve2 \n" << std::endl;
  auto start = std::chrono::steady_clock::now();

  CP<Itv> cp(config);
  cp.config.or_nodes = 1; // one CPU thread for now
  cp.preprocess(); // parsing, ternarizing, building iprop and propagators
  if(cp.iprop->is_bot()) { // check if the problem is unsatisfiable after preprocessing
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }
  const int num_V = cp.iprop->vars(); // data.size() => number of variables
  const int num_C = cp.iprop->num_deductions(); // bytecodes->size() => number of constraints

  // Based on the forward dependency (constraint -> dependent variables), biuld the reverse links (variable -> dependent constraints) for ternary constraints
  auto forward_dep_vars = [&](int constraint_id, auto reverse_dep_link) {
    // load the bytecode of the constraint
    auto bc = cp.iprop->load_deduce(constraint_id);
    int vx = bc.x.vid(), vy = bc.y.vid(), vz = bc.z.vid();
    // make reverse dependency links unique for each constraint
    reverse_dep_link(vx);
    if(vy != vx) { reverse_dep_link(vy); }
    if(vz != vx && vz != vy) { reverse_dep_link(vz); }
  };
  // Initialize the worklist fixpoint engine.
  WorklistFixpointCPU wl_engine(num_C, num_V, forward_dep_vars);

  // changed_vars collects the vids the search step (branch/backtrack/BAB bound)changes; 
  battery::vector<int, decltype(cp)::store_allocator_type> changed_vars(cp.store->get_allocator());
  cp.store->set_changed_vars(&changed_vars);
  wl_engine.activate_all();   // Initialize: activates all constraints once

  // Run one constraint: deduce_mask propagates and returns which operands changed
  // (0b100=x, 0b010=y, 0b001=z).
  auto run = [&](int c) {
    auto bc = cp.iprop->load_deduce(c);
    int mask = cp.iprop->deduce_mask(bc);
    if(mask & 0b100) { wl_engine.activate(bc.x.vid()); }
    if(mask & 0b010) { wl_engine.activate(bc.y.vid()); }
    if(mask & 0b001) { wl_engine.activate(bc.z.vid()); }
  };

  local::B has_changed = true;
  block_signal_ctrlc();
  while(!must_quit(cp) && check_timeout(cp, start) && has_changed) {
    has_changed = false;
    auto start2 = cp.stats.start_timer_host();
    // 1. fixpoint propagation
    cp.stats.fixpoint_iterations += wl_engine.fixpoint(run, [&](){ return cp.iprop->is_bot(); });
    start2 = cp.stats.stop_timer(Timer::FIXPOINT, start2);
    assert(cp.iprop->num_deductions() == num_C);   // search must not add propagators
    bool must_prune = cp.on_node();

    if(cp.iprop->is_bot()) {
      cp.on_failed_node(); // increment fails
      wl_engine.reset();   // is_bot early-stop may leave stale queue entries
    }
    else if(cp.search_tree->template is_extractable<AtomicExtraction>()) { // check if all domains are singletons
      has_changed |= cp.bab->deduce(); // update the best solution and enfoce the next search to be better than the current best
      must_prune |= cp.on_solution_node();
    }

    start2 = cp.stats.stop_timer(Timer::SELECT_FP_FUNCTIONS, start2);
    // 2. search: branch or backtrack
    has_changed |= cp.search_tree->deduce();
    // re-seed: activate dependents of every variable the search step changed.
    // changed_vars was filled by bab->deduce and search_tree->deduce, via VStore's deduce(tell)/restore. 
    for(int i = 0; i < changed_vars.size(); ++i) { wl_engine.activate(changed_vars[i]); }
    changed_vars.clear();
    cp.stats.stop_timer(Timer::SEARCH, start2);
    if(must_prune) { break; }
  }
  cp.store->set_changed_vars(nullptr);   // detach before changed_vars goes out of scope
  cp.print_final_solution();
  cp.print_mzn_statistics();
}
#else
void cpu_solve2(const Configuration<battery::standard_allocator>& config) {
  printf("%% ERROR: -arch cpu2 requires the PIR backend (build without TURBO_IPC_ABSTRACT_DOMAIN).\n");
}
#endif

#endif

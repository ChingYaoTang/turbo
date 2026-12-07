// Copyright 2026 Ching-Yao Tang
//
// Direct tests of the state cpu3's search threads share and mutate (`SharedProgress`).
// Every end-to-end gate of the solver runs a single search thread, so a lost update or a
// subproblem index handed out twice changes no solver output at all: these tests are the only
// place where the atomicity of the four operations is observable. Each one therefore starts
// eight threads and releases them together, so that the operation under test really is
// contended -- eight calls made one after another from one thread prove nothing about a
// compare-and-swap loop.
//
// No assertion is made from a spawned thread: each thread accumulates into its own slot and
// the main thread checks the invariants after the join.

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

namespace {

constexpr size_t num_threads = 8;

/** Releases every thread at the same instant, so that the contended operation really is
 *  contended. Spinning is deliberate: a condition variable would wake the threads one at a
 *  time through its mutex and serialise exactly the overlap these tests need. */
class SpinBarrier {
  std::atomic<size_t> arrived;
  const size_t expected;
public:
  explicit SpinBarrier(size_t expected): arrived(0), expected(expected) {}
  void wait() {
    arrived.fetch_add(1);
    while(arrived.load() < expected) { std::this_thread::yield(); }
  }
};

/** Runs `body(t)` on `num_threads` threads released together, and joins them all. */
template <class F>
void run_contended(const F& body) {
  SpinBarrier barrier(num_threads);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for(size_t t = 0; t < num_threads; ++t) {
    threads.emplace_back([&barrier, &body, t]{ barrier.wait(); body(t); });
  }
  for(std::thread& thread : threads) { thread.join(); }
}

size_t total(const std::vector<size_t>& per_thread) {
  size_t sum = 0;
  for(size_t v : per_thread) { sum += v; }
  return sum;
}

} // namespace

// The queue is an index allocator: no subproblem may be solved twice and none may be left
// unsolved. Worker `i` starts on subproblem `i`, so the counter starts at the number of
// workers and the queue hands out `num_threads` .. `num_subproblems - 1`.
TEST(SharedProgress, TakeNextHandsOutEachIndexExactlyOnce) {
  constexpr size_t num_subproblems = 10000;
  cpu3::SharedProgress G(num_threads);
  std::vector<std::vector<size_t>> taken(num_threads);
  run_contended([&](size_t t) {
    for(;;) {
      const size_t k = G.take_next_subproblem();
      if(k >= num_subproblems) { break; }
      taken[t].push_back(k);
    }
  });

  std::vector<size_t> all;
  for(const std::vector<size_t>& per_thread : taken) {
    all.insert(all.end(), per_thread.begin(), per_thread.end());
  }
  std::sort(all.begin(), all.end());
  ASSERT_EQ(all.size(), num_subproblems - num_threads);
  // Both halves of the invariant, counted separately: a sorted run of the right length could
  // still contain a duplicate paired with a hole.
  size_t handed_out_twice = 0;
  size_t skipped = 0;
  for(size_t i = 1; i < all.size(); ++i) {
    if(all[i] == all[i - 1]) { ++handed_out_twice; }
    else { skipped += all[i] - all[i - 1] - 1; }
  }
  EXPECT_EQ(handed_out_twice, size_t{0});
  EXPECT_EQ(skipped, size_t{0});
  EXPECT_EQ(all.front(), num_threads);
  EXPECT_EQ(all.back(), num_subproblems - 1);
  // Each thread consumed exactly one index past the end before it left the queue.
  EXPECT_EQ(G.next_subproblem.load(), num_subproblems + num_threads);
}

// Thread `t` publishes base-t, base-(t+8), ...: its own sequence descends, and at every
// iteration all eight threads are competing to tighten the same bound, which is 16000
// overlapping read-modify-writes over the run.
TEST(SharedProgress, PublishBoundKeepsTheBestUnderContention) {
  constexpr size_t iterations = 2000;
  constexpr cpu3::value_t base = 1000000;
  cpu3::SharedProgress G(num_threads);
  std::vector<cpu3::value_t> best_improvement(num_threads, cpu3::SharedProgress::no_bound);
  std::vector<size_t> regressions(num_threads, 0);
  run_contended([&](size_t t) {
    cpu3::value_t tightest_seen = cpu3::SharedProgress::no_bound;
    for(size_t i = 0; i < iterations; ++i) {
      const cpu3::value_t v = base - static_cast<cpu3::value_t>(i * num_threads + t);
      if(G.publish_bound(v)) {
        best_improvement[t] = std::min(best_improvement[t], v);
        tightest_seen = std::min(tightest_seen, v);
      }
      // The shared bound only ever tightens, so no thread can observe it looser than the
      // tightest value it has already published or read. A read-modify-write that is not
      // atomic drops a better bound, and that shows up here as the bound moving back up.
      const cpu3::value_t now = G.global_best_bound.load();
      if(now > tightest_seen) { ++regressions[t]; }
      else { tightest_seen = now; }
    }
  });

  EXPECT_EQ(total(regressions), size_t{0});
  const cpu3::value_t global_min =
    base - static_cast<cpu3::value_t>(iterations * num_threads - 1);
  EXPECT_EQ(G.global_best_bound.load(), global_min);
  // No improvement that publish_bound reported was lost afterwards.
  for(size_t t = 0; t < num_threads; ++t) {
    EXPECT_LE(G.global_best_bound.load(), best_improvement[t]);
  }
}

// Thread `t` targets t, t+8, t+16, ...: the eight threads interleave, so each one regularly
// raises to a target another thread has already passed (the no-op path) and regularly raises
// past every other thread (the winning path). The counter is read after every single raise,
// so a transient regression is caught and not just a wrong final value.
TEST(SharedProgress, RaiseNextSubproblemIsMonotone) {
  constexpr size_t raises = 2000;
  cpu3::SharedProgress G(num_threads);
  std::vector<size_t> regressions(num_threads, 0);
  std::vector<size_t> below_target(num_threads, 0);
  run_contended([&](size_t t) {
    size_t observed = 0;
    for(size_t i = 0; i < raises; ++i) {
      const size_t target = i * num_threads + t;
      G.raise_next_subproblem(target);
      const size_t now = G.next_subproblem.load();
      if(now < observed) { ++regressions[t]; }   // the counter moved backwards
      if(now < target) { ++below_target[t]; }    // the raise did not reach its own target
      observed = now;
    }
  });

  EXPECT_EQ(total(regressions), size_t{0});
  EXPECT_EQ(total(below_target), size_t{0});
  EXPECT_EQ(G.next_subproblem.load(), raises * num_threads - 1);
}

// 800 calls from eight threads at once, three of which may increment. The limit must be
// reported by exactly one of them, and the counter must stop at the limit so that the run
// reports the same number of solutions as a sequential one.
TEST(SharedProgress, CountSolutionReachesTheLimitExactlyOnce) {
  constexpr size_t limit = 3;
  constexpr size_t calls_per_thread = 100;
  cpu3::SharedProgress G(num_threads);
  std::vector<size_t> reached(num_threads, 0);
  run_contended([&](size_t t) {
    for(size_t i = 0; i < calls_per_thread; ++i) {
      if(G.count_solution(limit)) { ++reached[t]; }
    }
  });

  EXPECT_EQ(total(reached), size_t{1});
  EXPECT_EQ(G.solutions_found.load(), limit);
}

// `-a` sets stop_after_n_solutions to 0, which means "enumerate everything": the cap that
// keeps the counter at the limit must not apply, or complete enumeration would stop on its
// first solution.
TEST(SharedProgress, CountSolutionWithoutALimitNeverStops) {
  constexpr size_t calls_per_thread = 100;
  cpu3::SharedProgress G(num_threads);
  std::vector<size_t> reached(num_threads, 0);
  run_contended([&](size_t t) {
    for(size_t i = 0; i < calls_per_thread; ++i) {
      if(G.count_solution(0)) { ++reached[t]; }
    }
  });

  EXPECT_EQ(total(reached), size_t{0});
  EXPECT_EQ(G.solutions_found.load(), num_threads * calls_per_thread);
}

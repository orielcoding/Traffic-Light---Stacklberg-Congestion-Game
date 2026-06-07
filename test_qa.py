"""QA validation script for the SCG simulation pipeline.

Validates correctness of each component:
  1. Cost functions (BPR analytical properties)
  2. Solvers (SO <= WE, flow conservation, path vs edge consistency)
  3. Policy search (FKM improves over naive, grid search finds minimum)
  4. Scenario sampling (deterministic seeding, valid structure)
  5. End-to-end sweep on a small network

Run:
    python test_qa.py
"""

import sys
import numpy as np

from cost_functions import BPRCost, PolynomialCost
from networks import get_network, braess_network, triple_junction
from solvers import (solve_social_optimum, solve_wardrop_equilibrium,
                     _is_multi_od, _wardrop_gap, _get_incidence,
                     _get_we_null_space, WardropConvergenceError)
from simulation import (
    sample_cost_functions, sample_junction_delays, sample_demand,
    naive_delay_vector, _movement_delays_to_path_delays,
    tlc_grid_search, tlc_fkm_search,
    sample_scenarios, run_method_on_scenario,
    _project_to_simplex,
)

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def test_cost_functions():
    print("\n=== Cost Functions ===")
    bpr = BPRCost(free_flow=10.0, capacity=100.0, alpha=0.15, beta=4)

    # c(0) should equal free_flow (no congestion, no delay)
    check("BPR c(0) = free_flow", abs(bpr.cost(0) - 10.0) < 1e-10)

    # cost is monotonically increasing
    c1 = bpr.cost(50)
    c2 = bpr.cost(100)
    check("BPR monotonic", c1 < c2, f"c(50)={c1:.4f} >= c(100)={c2:.4f}")

    # delay adds linearly
    c_no_delay = bpr.cost(50, delay=0)
    c_with_delay = bpr.cost(50, delay=5.0)
    check("BPR delay additive",
          abs(c_with_delay - c_no_delay - 5.0) < 1e-10)

    # integral(x) should be > 0 for x > 0
    check("BPR integral > 0", bpr.integral(50) > 0)

    # social_cost_term = x * c(x)
    x = 42.0
    check("BPR social_cost = x*c(x)",
          abs(bpr.social_cost_term(x) - x * bpr.cost(x)) < 1e-10)

    # Numerical integral check: integral should approximate sum of c(t)*dt
    n = 10000
    xs = np.linspace(0, 50, n)
    dx = xs[1] - xs[0]
    numerical = sum(bpr.cost(t) * dx for t in xs)
    analytical = bpr.integral(50)
    rel_err = abs(numerical - analytical) / analytical
    check("BPR integral vs numerical", rel_err < 0.01,
          f"rel_err={rel_err:.6f}")

    # Polynomial cost
    poly = PolynomialCost([1.0, 0.5, 0.1])  # 1 + 0.5x + 0.1x^2
    check("Poly c(0) = a0", abs(poly.cost(0) - 1.0) < 1e-10)
    check("Poly c(2) correct",
          abs(poly.cost(2) - (1 + 0.5*2 + 0.1*4)) < 1e-10)


def test_solvers():
    print("\n=== Solvers ===")
    net = braess_network()
    num_edges = len(net['edges'])
    num_paths = len(net['paths'])
    np.random.seed(42)

    bpr_cfs = [BPRCost(np.random.uniform(5, 50),
                       np.random.uniform(20, 80), 0.15, 4)
               for _ in range(num_edges)]
    demand = 30.0

    # Build movement-based path delays
    junction_totals = {j: np.random.uniform(10, 50) for j in net['junctions']}
    mov_delays = naive_delay_vector(net, junction_totals)
    path_delays = _movement_delays_to_path_delays(net, mov_delays)

    # Solve both
    _, x_so, sc_so = solve_social_optimum(net, bpr_cfs, path_delays, demand,
                                           method='path')
    f_we, x_we, sc_we = solve_wardrop_equilibrium(net, bpr_cfs, path_delays, demand)

    # SO <= WE (social optimum should be at least as good)
    check("SO <= WE", sc_so <= sc_we + 1e-6,
          f"SO={sc_so:.4f} > WE={sc_we:.4f}")

    # Flow conservation: total flow = demand
    check("WE flow conservation",
          abs(sum(f_we) - demand) < 1e-6,
          f"sum(f)={sum(f_we):.6f} != {demand}")

    # All flows non-negative
    check("WE flows >= 0", all(f >= -1e-10 for f in f_we))

    # Edge flows match path flows via incidence
    from solvers import _get_incidence
    A = _get_incidence(net)
    x_from_f = A @ f_we
    check("WE edge flows consistent",
          np.allclose(x_from_f, x_we, atol=1e-6))

    # Zero delays: SO should equal WE when there's no delay distortion
    zero_pd = np.zeros(num_paths)
    _, _, sc_so_0 = solve_social_optimum(net, bpr_cfs, zero_pd, demand)
    _, _, sc_we_0 = solve_wardrop_equilibrium(net, bpr_cfs, zero_pd, demand)
    check("Zero delay: SO <= WE",
          sc_so_0 <= sc_we_0 + 1e-6)


def test_simplex_projection():
    print("\n=== Simplex Projection ===")
    # Project onto simplex with total=10
    v = np.array([3.0, -1.0, 12.0, 1.0])
    proj = _project_to_simplex(v, 10.0)
    check("Proj sums to total", abs(proj.sum() - 10.0) < 1e-10)
    check("Proj all >= 0", all(proj >= -1e-10))

    # Identity: already on simplex
    v2 = np.array([2.0, 3.0, 5.0])
    proj2 = _project_to_simplex(v2, 10.0)
    check("Proj identity", np.allclose(proj2, v2, atol=1e-10))


def test_policy_search():
    print("\n=== Policy Search ===")
    net = braess_network()
    num_edges = len(net['edges'])
    np.random.seed(99)

    bpr_cfs = [BPRCost(np.random.uniform(5, 50),
                       np.random.uniform(20, 80), 0.15, 4)
               for _ in range(num_edges)]
    demand = 25.0
    junction_totals = {j: np.random.uniform(20, 100)
                       for j in net['junctions']}

    # Naive WE cost
    naive_mov = naive_delay_vector(net, junction_totals)
    naive_pd = _movement_delays_to_path_delays(net, naive_mov)
    _, _, sc_naive = solve_wardrop_equilibrium(net, bpr_cfs, naive_pd, demand)

    # Grid search should find <= naive
    config_bf = {'brute_force_n_steps': 3, 'brute_force_n_jobs': 1}
    sc_grid = tlc_grid_search(net, bpr_cfs, junction_totals, demand, config_bf)
    check("Grid search <= naive WE", sc_grid <= sc_naive + 1e-6,
          f"grid={sc_grid:.4f} > naive={sc_naive:.4f}")

    # FKM should find <= naive (with enough iterations)
    config_fkm = {
        'policy_search_max_iter': 200,
        'policy_search_n_restarts': 3,
        'policy_search_step_size': 0.001,
        'fkm_delta': 2.0,
    }
    np.random.seed(42)
    sc_fkm = tlc_fkm_search(net, bpr_cfs, junction_totals, demand, config_fkm)
    check("FKM <= naive WE", sc_fkm <= sc_naive + 1e-3,
          f"fkm={sc_fkm:.4f} > naive={sc_naive:.4f}")

    # FKM and grid should be in same ballpark
    rel_diff = abs(sc_grid - sc_fkm) / max(sc_grid, 1e-12)
    check("FKM close to grid (< 20%)", rel_diff < 0.20,
          f"grid={sc_grid:.4f} fkm={sc_fkm:.4f} rel={rel_diff:.4f}")


def test_scenario_sampling():
    print("\n=== Scenario Sampling ===")
    net = braess_network()
    config = {
        'cost_function_type': 'bpr',
        'bpr_alpha': 0.15, 'bpr_beta': 4,
        'bpr_free_flow_range': (5.0, 50.0),
        'bpr_capacity_range': (20.0, 80.0),
        'delay_budget_range': (10.0, 100.0),
        'demand_range': (10, 40),
        'so_solver': 'path',
    }

    # Deterministic: same seed -> same results
    s1 = sample_scenarios(net, config, 5, seed=123)
    s2 = sample_scenarios(net, config, 5, seed=123)
    match = True
    for a, b in zip(s1, s2):
        if a is None and b is None:
            continue
        if a is None or b is None:
            match = False
            break
        if abs(a['so'] - b['so']) > 1e-10:
            match = False
            break
    check("Deterministic seeding", match)

    # Valid scenario structure
    valid = [s for s in s1 if s is not None]
    check("At least 1 valid scenario", len(valid) > 0)
    if valid:
        s = valid[0]
        check("Scenario has 'so'", 'so' in s)
        check("Scenario has 'cost_functions'", 'cost_functions' in s)
        check("Scenario has 'demand'", 'demand' in s)
        check("Scenario has 'junction_totals'", 'junction_totals' in s)
        check("Scenario SO > 0", s['so'] > 0)
        check("Scenario SC_naive > 0", s['sc_wardrop_naive'] > 0)
        check("Scenario has no 'passed' key", 'passed' not in s)


def test_run_method_on_scenario():
    print("\n=== run_method_on_scenario ===")
    net = braess_network()
    config = {
        'cost_function_type': 'bpr',
        'bpr_alpha': 0.15, 'bpr_beta': 4,
        'bpr_free_flow_range': (5.0, 50.0),
        'bpr_capacity_range': (20.0, 80.0),
        'delay_budget_range': (10.0, 100.0),
        'demand_range': (10, 40),
        'so_solver': 'path',
    }

    scenarios = sample_scenarios(net, config, 3, seed=77)
    valid = [s for s in scenarios if s is not None]
    check("Has valid scenarios for method test", len(valid) > 0)

    if valid:
        s = valid[0]
        # FKM
        fkm_cfg = {**config,
                    'policy_search_method': 'fkm',
                    'policy_search_max_iter': 50,
                    'policy_search_n_restarts': 2,
                    'policy_search_step_size': 0.001,
                    'fkm_delta': 2.0}
        ratio = run_method_on_scenario(s, net, fkm_cfg, method_seed=42)
        check("FKM returns ratio", ratio is not None)
        if ratio is not None:
            check("FKM ratio > 0", ratio > 0, f"ratio={ratio}")
            check("FKM ratio finite", np.isfinite(ratio))

    # None scenario
    result_none = run_method_on_scenario(None, net, config, method_seed=0)
    check("None scenario returns None", result_none is None)


def test_network_structure():
    print("\n=== Network Structure ===")
    for name in ['braess', 'double_junction_braess', 'triple_junction']:
        net = get_network(name)
        check(f"{name}: has edges", len(net['edges']) > 0)
        check(f"{name}: has paths", len(net['paths']) > 0)
        check(f"{name}: has junctions", len(net['junctions']) > 0)
        check(f"{name}: has od_pair", 'od_pair' in net)
        check(f"{name}: has movements", 'movements' in net)
        check(f"{name}: has num_movements", 'num_movements' in net)
        check(f"{name}: has path_movement_indices",
              'path_movement_indices' in net)

        # All path edges are valid edge indices
        num_edges = len(net['edges'])
        for p in net['paths']:
            for e in p:
                if e < 0 or e >= num_edges:
                    check(f"{name}: valid edge index", False, f"edge {e}")
                    break
        else:
            check(f"{name}: all path edges valid", True)

        # Junction edges are valid
        for j, inc in net['junctions'].items():
            for e in inc:
                if e < 0 or e >= num_edges:
                    check(f"{name}: valid junction edge", False, f"edge {e}")
                    break
            # Junction incoming edges actually point to the junction node
            for e in inc:
                _, v = net['edges'][e]
                if v != j:
                    check(f"{name}: junction edge target", False,
                          f"edge {e} -> {v} != {j}")
                    break
        else:
            check(f"{name}: junction edges correct", True)

        # Movement validity: each (in_e, out_e) pair at junction j must
        # have in_e ending at j and out_e starting at j
        movs_ok = True
        for j, mov_list in net['movements'].items():
            for in_e, out_e in mov_list:
                if net['edges'][in_e][1] != j or net['edges'][out_e][0] != j:
                    check(f"{name}: valid movement", False,
                          f"({in_e},{out_e}) at {j}")
                    movs_ok = False
                    break
            if not movs_ok:
                break
        if movs_ok:
            check(f"{name}: all movements valid", True)

        # path_movement_indices length matches paths
        check(f"{name}: path_movement_indices len",
              len(net['path_movement_indices']) == len(net['paths']))


def test_end_to_end():
    """Small end-to-end test: sample scenarios + run FKM on braess."""
    print("\n=== End-to-End (braess, 3 scenarios, FKM) ===")
    net = braess_network()
    config = {
        'cost_function_type': 'bpr',
        'bpr_alpha': 0.15, 'bpr_beta': 4,
        'bpr_free_flow_range': (5.0, 50.0),
        'bpr_capacity_range': (20.0, 80.0),
        'delay_budget_range': (10.0, 100.0),
        'demand_range': (10, 40),
        'so_solver': 'path',
        'policy_search_method': 'fkm',
        'policy_search_max_iter': 50,
        'policy_search_n_restarts': 2,
        'policy_search_step_size': 0.001,
        'fkm_delta': 2.0,
    }

    scenarios = sample_scenarios(net, config, 3, seed=55)
    ratios = []
    for i, s in enumerate(scenarios):
        r = run_method_on_scenario(s, net, config, method_seed=i)
        if r is not None:
            ratios.append(r)

    check("E2E: got ratios", len(ratios) > 0)
    if ratios:
        check("E2E: all ratios > 0", all(r > 0 for r in ratios))
        check("E2E: all ratios finite", all(np.isfinite(r) for r in ratios))
        mean_ratio = np.mean(ratios)
        # Ratio should be reasonable (typically 0.5 - 2.0 range)
        check("E2E: mean ratio in [0.1, 10]",
              0.1 < mean_ratio < 10.0,
              f"mean={mean_ratio:.4f}")


def test_wardrop_gap_and_retry():
    """Wardrop gap check, null-space retry, and WardropConvergenceError."""
    print("\n=== Wardrop Gap Check and Retry ===")

    # ------------------------------------------------------------------ #
    # Shared setup: Braess network, BPR costs, zero delays                #
    # ------------------------------------------------------------------ #
    net = braess_network()
    num_edges = len(net['edges'])
    num_paths = len(net['paths'])
    np.random.seed(13)
    bpr_cfs = [BPRCost(np.random.uniform(5, 50),
                       np.random.uniform(20, 80), 0.15, 4)
               for _ in range(num_edges)]
    demand = 20.0
    zero_pd = np.zeros(num_paths)
    A = _get_incidence(net)
    ff  = np.array([cf.free_flow  for cf in bpr_cfs])
    cap = np.array([cf.capacity   for cf in bpr_cfs])
    alpha = bpr_cfs[0].alpha
    beta  = bpr_cfs[0].beta

    def c_edge_at(f):
        x = A @ np.clip(f, 0, None)
        return ff * (1.0 + alpha * np.power(x / cap, beta))

    # T1 — Gap is small at the WE solution returned by the solver
    f_we, _, _ = solve_wardrop_equilibrium(net, bpr_cfs, zero_pd, demand,
                                           we_gap_tol=1e-4, we_max_retries=10)
    gap_we = _wardrop_gap(f_we, A, c_edge_at(f_we), zero_pd, net)
    check("T1: WE gap <= 1e-4", gap_we <= 1e-4, f"gap={gap_we:.2e}")

    # T2 — _wardrop_gap detects non-WE and is near-zero at WE
    # Strategy: at uniform flow the BPR costs on different paths generally differ
    # (random free_flow / capacity), so at least one path will be more expensive
    # than the minimum → gap > 0.  If the instance is degenerate (all paths
    # equal at uniform flow, meaning uniform IS the WE), we skip the positivity
    # assertion and only check that the WE gap is near zero.
    f_unif = np.full(num_paths, demand / num_paths)
    c_unif = c_edge_at(f_unif)
    pc_unif = A.T @ c_unif + zero_pd
    gap_unif = _wardrop_gap(f_unif, A, c_unif, zero_pd, net)
    path_costs_vary = float(np.max(pc_unif) - np.min(pc_unif)) > 1e-6
    if path_costs_vary:
        check("T2: Uniform-flow gap > 0 (path costs differ, not WE)",
              gap_unif > 1e-10,
              f"gap_unif={gap_unif:.2e}")
    else:
        check("T2: Uniform flow is WE (symmetric instance) — gap=0 expected",
              gap_unif < 1e-6, f"gap_unif={gap_unif:.2e}")
    # Regardless: WE solution should have near-zero gap
    gap_we_t2 = _wardrop_gap(f_we, A, c_edge_at(f_we), zero_pd, net)
    check("T2: WE solution gap is near zero (<= 1e-6)",
          gap_we_t2 <= 1e-6, f"gap_we={gap_we_t2:.2e}")

    # T3 — WardropConvergenceError is raised for an impossible tolerance
    # gap >= 0 always, so we_gap_tol = -1.0 is guaranteed to fail
    raised = False
    err = None
    try:
        solve_wardrop_equilibrium(net, bpr_cfs, zero_pd, demand,
                                  we_gap_tol=-1.0, we_max_retries=0)
    except WardropConvergenceError as e:
        raised = True
        err = e
    check("T3: WardropConvergenceError raised (impossible tol)",  raised)
    if err is not None:
        check("T3: error.gap >= 0",       err.gap >= 0,        f"gap={err.gap}")
        check("T3: error.gap_tol == -1.0", err.gap_tol == -1.0,
              f"gap_tol={err.gap_tol}")
        check("T3: error.n_retries == 0",  err.n_retries == 0,
              f"n_retries={err.n_retries}")
        check("T3: is RuntimeError subclass",
              isinstance(err, RuntimeError))

    # T4 — Retry on Triple Junction (8 paths, 9 edges; null space likely non-trivial)
    net_tj = triple_junction()
    num_edges_tj = len(net_tj['edges'])
    num_paths_tj = len(net_tj['paths'])
    np.random.seed(17)
    bpr_cfs_tj = [BPRCost(np.random.uniform(5, 50),
                           np.random.uniform(20, 80), 0.15, 4)
                  for _ in range(num_edges_tj)]
    demand_tj = 15.0
    junction_totals_tj = {j: 20.0 for j in net_tj['junctions']}
    mov_delays_tj = naive_delay_vector(net_tj, junction_totals_tj)
    pd_tj = _movement_delays_to_path_delays(net_tj, mov_delays_tj)

    A_tj = _get_incidence(net_tj)
    ff_tj  = np.array([cf.free_flow for cf in bpr_cfs_tj])
    cap_tj = np.array([cf.capacity  for cf in bpr_cfs_tj])

    def c_edge_tj(f):
        x = A_tj @ np.clip(f, 0, None)
        return ff_tj * (1.0 + 0.15 * np.power(x / cap_tj, 4))

    # Solve with 0 retries to capture initial gap
    try:
        f0_tj, _, _ = solve_wardrop_equilibrium(
            net_tj, bpr_cfs_tj, pd_tj, demand_tj,
            we_gap_tol=-1.0, we_max_retries=0)   # forces error to read gap
    except WardropConvergenceError as e:
        gap_initial_tj = e.gap
    else:
        # No error means gap was already <= -1.0 which is impossible —
        # compute gap manually instead
        gap_initial_tj = _wardrop_gap(f0_tj, A_tj, c_edge_tj(f0_tj), pd_tj, net_tj)

    # Now solve with retries allowed
    f_tj, _, _ = solve_wardrop_equilibrium(
        net_tj, bpr_cfs_tj, pd_tj, demand_tj,
        we_gap_tol=1e-4, we_max_retries=15)
    gap_final_tj = _wardrop_gap(f_tj, A_tj, c_edge_tj(f_tj), pd_tj, net_tj)
    check("T4: WE gap <= 1e-4 after retries (triple junction)",
          gap_final_tj <= 1e-4, f"gap={gap_final_tj:.2e}")
    if gap_initial_tj > 1e-4:
        check("T4: Retry strictly reduced gap",
              gap_final_tj < gap_initial_tj,
              f"initial={gap_initial_tj:.2e} final={gap_final_tj:.2e}")
    else:
        # First solve was already good — retry mechanism not needed here
        check("T4: First solve already converged (retry not needed)", True)

    # T5 — SC invariance: two path flows with same edge flows give same SC
    # Construct delta_f in null space of [A; 1^T] (demand-preserving, edge-flow-preserving)
    ns = _get_we_null_space(A, net)
    if ns.shape[1] > 0:
        # Build an alternative f by perturbing along null space
        rng_t5 = np.random.default_rng(seed=99)
        coeffs = rng_t5.standard_normal(ns.shape[1])
        direction = ns @ coeffs
        direction *= (demand * 0.05) / (np.linalg.norm(direction) + 1e-30)
        f1 = np.clip(f_we + direction, 0, None)
        # Re-normalise to preserve demand
        f1 *= demand / f1.sum()

        x1 = A @ f1
        sc1 = float(np.sum(x1 * ff * (1.0 + alpha * np.power(x1 / cap, beta))))
        x_we = A @ f_we
        sc_we_cong = float(np.sum(x_we * ff * (1.0 + alpha * np.power(x_we / cap, beta))))
        # With zero delays, SC = congestion cost only, and depends only on edge flows.
        # The null-space shift changes f but not A@f, so x1 ≈ x_we and sc1 ≈ sc_we_cong.
        check("T5: SC invariant across null-space shifts of f (zero delays)",
              abs(sc1 - sc_we_cong) < 1e-6,
              f"|SC(f1)-SC(f_we)|={abs(sc1-sc_we_cong):.2e}")
    else:
        check("T5: No null space on Braess (full-rank A) — SC invariance trivially holds",
              True)

    # T6 — Null space is cached (computed only once per network)
    net6 = braess_network()
    A6 = _get_incidence(net6)
    ns1 = _get_we_null_space(A6, net6)
    ns2 = _get_we_null_space(A6, net6)
    check("T6: Null space cached (same object on second call)", ns1 is ns2)
    check("T6: '_we_null_space' key present on network dict",
          '_we_null_space' in net6)


if __name__ == '__main__':
    print("SCG QA Validation")
    print("=" * 60)

    test_cost_functions()
    test_simplex_projection()
    test_network_structure()
    test_solvers()
    test_policy_search()
    test_scenario_sampling()
    test_run_method_on_scenario()
    test_end_to_end()
    test_wardrop_gap_and_retry()

    print(f"\n{'=' * 60}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    if FAIL > 0:
        print("SOME TESTS FAILED!")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED")
        sys.exit(0)

CONFIG = {
    # Networks to simulate
    'networks': ['double_junction_braess'],

    # Cost function type: 'bpr' or 'polynomial'
    'cost_function_type': 'bpr',

    # BPR: c(x) = free_flow * (1 + alpha * (x / capacity)^beta) + delay
    'bpr_alpha': 0.15,
    'bpr_beta': 4,
    'bpr_free_flow_range': (0.0, 200.0),
    'bpr_capacity_range': (10, 200.0),

    # Polynomial: c(x) = sum_{k=0}^{max_rank} a_k * x^k + delay
    'poly_max_rank': 1,
    'poly_coeff_range': (0, 10.0),

    # Junction delay budget: sampled from U(lo, hi) per junction
    'delay_budget_range': (30.0, 120.0),

    # Demand: sampled from U(lo, hi)
    'demand_range': (1, 200),

    # Total sampling attempts per network (most will be filtered)
    'N': 50,

    # TLC grid search step size (brute_force only)
    'tlc_grid_step': 5,

    # Policy search method: 'brute_force' | 'gradient' | 'fkm'
    'policy_search_method': 'fkm',

    # Gradient projection and FKM shared settings
    'policy_search_max_iter':    400,
    'policy_search_n_restarts':  1,
    'policy_search_step_size':   0.01,   # η: learning rate

    # Gradient projection only: finite-difference epsilon
    'policy_search_fd_eps':      1e-4,

    # FKM only: perturbation radius δ
    'fkm_delta':                 2.0,

    # SO baseline: 'no_delay' (zero delays, no filter) or 'naive' (random delays, 5% filter)
    'so_baseline': 'no_delay',

    # Filtering: SO must beat WE_naive by at least this fraction (only when so_baseline='naive')
    'filter_threshold': 0.05,
}

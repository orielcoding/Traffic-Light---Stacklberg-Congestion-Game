CONFIG = {
    # Networks to simulate
    'networks': ['braess'],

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
    'delay_budget_range': (30.0, 70.0),

    # Demand: sampled from U(lo, hi)
    'demand_range': (1, 200),

    # Total sampling attempts per network (most will be filtered)
    'N': 1000,

    # TLC grid search step size
    'tlc_grid_step': 5,

    # Filtering: SO_naive must beat Wardrop_naive by at least this fraction
    'filter_threshold': 0.05,
}

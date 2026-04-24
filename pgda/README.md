# PGDA

`pgda/` implements an exact-count pivot-based group disaggregation algorithm for cases where you know:

- one aggregate load curve per group
- the exact number of members in that group
- a database of individual candidate profiles

## Algorithm

For each group `g` with aggregate profile `P_g(t)` and exact count `N_g`:

1. Prefilter candidates by group plausibility:
   - peak filter: `max(P_m) <= alpha * max(P_g)`
   - energy filter: `sum_t P_m(t) <= beta * sum_t P_g(t)`
2. Random diversity stage:
   - randomly select a small subset while keeping
     `max(P_random,g) <= R_random * min(P_g)`
   - also enforce exact-count feasibility after each random pick
3. Recursive normalized reference matching:
   - compute residual target
   - compute normalized reference profile
   - extract pivot pairs
   - rank remaining candidates by pivot similarity
4. Exact-count beam search:
   - expand only candidates that keep the remaining slots feasible
   - keep a small beam of best partial solutions
   - switch to full candidate expansion near the last few slots
5. Local refinement:
   - try one-for-one swaps
   - keep a swap only if it improves the matching objective

## Main API

- `PGDASelector.select_group(...)` for a single group
- `disaggregate_groups(...)` for several groups

## Aggregate Bundle Format

`pgda/` accepts this aggregate bundle layout:

- `aggregate_timeseries.parquet`
  - columns: `group_id`, `epoch`, `ldn_watt`, `odn_watt`, `group_size`
- `group_membership.parquet`
  - columns: `group_id`, `member_order`, `source_file`, `profile_id`
- `profile_catalog.parquet`
  - columns: `source_file`, `profile_id`
- `file_usage_summary.parquet`
  - optional for the algorithm, preserved for compatibility

The candidate database is loaded from source parquet files in a separate directory.
Each source parquet is expected to contain:

- `profile_id` or `id`
- `epoch`
- `ldn_watt`
- `odn_watt`

Use:

```python
from pgda import load_aggregate_problem

problem = load_aggregate_problem(
    "data/toy_aggregates",
    source_profile_dir="data/toy_profiles",
)
```

"""Risk-aware MILP spending plan optimizer (Agent 4)."""

from src.models.spending_plan_solver import solve_spending_plan

optimize_spending_plan = solve_spending_plan
milp_spending_plan = solve_spending_plan
build_spending_plan = solve_spending_plan
run_spending_plan_milp = solve_spending_plan

__all__ = [
    "solve_spending_plan",
    "optimize_spending_plan",
    "milp_spending_plan",
    "build_spending_plan",
    "run_spending_plan_milp",
]
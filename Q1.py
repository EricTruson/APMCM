import numpy as np
from kaiwu.classical import SimulatedAnnealingOptimizer


# Construct QUBO matrix
def construct_QUBO_matrix(demand, p, penalty_weight=1e3):
    """
    Construct a QUBO matrix for optimizing AR model parameters.
    :param demand: List of historical demand data
    :param p: Order of the AR model
    :param penalty_weight: Weight of the penalty function
    :return: QUBO matrix
    """
    T = len(demand)  # Length of data
    n = p + 1  # Number of decision variables (p autoregressive coefficients + constant term)
    Q = np.zeros((n, n))

    # Build quadratic terms in the objective function
    for t in range(p, T):
        for i in range(p):
            for j in range(p):
                Q[i, j] += demand[t - i - 1] * demand[t - j - 1]

        # Interactions between autoregressive coefficients and constant term
        for i in range(p):
            Q[i, -1] -= 2 * demand[t] * demand[t - i - 1]

        Q[-1, -1] += 1  # Quadratic term of the constant term

    # Add penalty function (e.g., constraints on parameter range)
    for i in range(n):
        Q[i, i] += penalty_weight

    return Q


# Solve QUBO using Kaiwu SDK simulated annealing algorithm
def solve_qubo_with_simulated_annealing(Q):
    """
    Solve a QUBO problem using Kaiwu SDK simulated annealing solver.
    :param Q: QUBO matrix
    :return: Optimal solution
    """
    optimizer = SimulatedAnnealingOptimizer(
        initial_temperature=5000,  # Initial temperature
        alpha=0.995,  # Cooling rate
        cutoff_temperature=0.1,  # Stopping temperature
        iterations_per_t=100,  # Iterations per temperature
        size_limit=50  # Number of solutions to output
    )
    solution = optimizer.solve(Q)
    return solution


# Predict demand based on the optimal solution
def predict_demand(optimal_solution, demand, p):
    """
    Predict the next month's demand based on the optimal solution.
    :param optimal_solution: Solution containing model parameters
    :param demand: Historical demand data
    :param p: Order of the AR model
    :return: Predicted value
    """
    c = optimal_solution[-1]  # Constant term
    phi = optimal_solution[:-1]  # Autoregressive coefficients excluding the constant term
    prediction = c + sum(phi[i] * demand[-(i + 1)] for i in range(p))
    return max(0, round(prediction))  # Ensure prediction is a non-negative integer


# Update the optimal solution comparison process
def update_optimal_solution(current_solution, best_solution, demand, p, lower_bound=9000, upper_bound=10000,
                            tolerance=100):
    """
    Compare the current solution with the best solution and update the best solution.
    :param current_solution: Current solution
    :param best_solution: Current best solution
    :param demand: Historical demand data
    :param p: Order of the AR model
    :param lower_bound: Lower bound of demand
    :param upper_bound: Upper bound of demand
    :param tolerance: Allowable fluctuation range
    :return: Updated best solution
    """
    current_prediction = predict_demand(current_solution, demand, p)
    best_prediction = predict_demand(best_solution, demand, p)

    # If the current prediction is within the valid range and is better than the best solution
    if lower_bound - tolerance <= current_prediction <= upper_bound + tolerance:
        if abs(current_prediction - (lower_bound + upper_bound) / 2) < abs(
                best_prediction - (lower_bound + upper_bound) / 2):
            return current_solution  # Update the best solution

    return best_solution  # Keep the original best solution


# Main program
if __name__ == "__main__":
    # Historical demand data
    demand = [9000, 9400, 9594, 9859, 9958, 10043, 10309, 10512, 10588]

    # Parameter settings
    p = 9  # Order of the AR model

    # Construct QUBO matrix
    Q = construct_QUBO_matrix(demand, p)
    print("QUBO Matrix:\n", Q)

    # Solve using simulated annealing
    try:
        solution = solve_qubo_with_simulated_annealing(Q)
        print("Solutions:\n", solution)

        # Initialize the best solution as the first solution
        best_solution = solution[0]  # Best solution
        print("Initial best solution:", best_solution)

        # Compare and update the best solution for each solution
        for s in solution[1:]:
            best_solution = update_optimal_solution(s, best_solution, demand, p)

        # Final prediction for October demand
        predicted_demand = predict_demand(best_solution, demand, p)
        print("Predicted October demand:", predicted_demand)

    except Exception as e:
        print(f"Failed to solve: {e}")

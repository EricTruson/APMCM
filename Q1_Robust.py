import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from kaiwu.classical import SimulatedAnnealingOptimizer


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


def add_noise_to_demand(demand, noise_level=0.01):
    """
    Add noise to historical demand data.
    :param demand: Original demand data
    :param noise_level: Noise amplitude, default is 1%.
    :return: Demand data with added noise
    """
    noisy_demand = [d + np.random.uniform(-noise_level * d, noise_level * d) for d in demand]
    return noisy_demand


def visualize_predictions(original_demand, predictions, noise_levels, unperturbed_prediction):
    """
    Visualize prediction results and robustness analysis of the model.
    :param original_demand: Original demand data
    :param predictions: Predictions under different noise levels
    :param noise_levels: Corresponding noise levels
    :param unperturbed_prediction: Prediction without perturbation
    """
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")

    # Original demand data
    plt.plot(range(1, len(original_demand) + 1), original_demand, label="Original Demand", marker="o")

    # Plot predictions under different noise levels
    for noise_level, pred in zip(noise_levels, predictions):
        plt.plot(len(original_demand) + 1, pred, marker="x", label=f"Prediction (Noise: {noise_level * 100:.1f}%)")

    # Plot the unperturbed prediction point for October
    plt.plot(len(original_demand) + 1, unperturbed_prediction, marker="*", color="red", label="October (Unperturbed)")

    # Beautify the chart
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    plt.xlabel("Time (Month)")
    plt.ylabel("Demand")
    plt.title("Demand Predictions with Different Noise Levels")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # Original historical demand data
    demand = [9000, 9400, 9594, 9859, 9958, 10043, 10309, 10512, 10588]

    # Parameter settings
    p = 9  # Order of the AR model
    penalty_weight = 1e3  # Default penalty function weight

    # Perform robustness analysis under different noise levels
    noise_levels = [0.05, 0.08]
    predictions_with_noise = []

    # Add an unperturbed prediction point for October
    Q_noisy_10 = construct_QUBO_matrix(demand, p, penalty_weight)
    solution_noisy_10 = solve_qubo_with_simulated_annealing(Q_noisy_10)

    if len(solution_noisy_10) == 0:
        print("No solution found for the noise-free prediction.")
        unperturbed_prediction = None
    else:
        best_solution_noisy_10 = solution_noisy_10[0]
        for s in solution_noisy_10[1:]:
            best_solution_noisy_10 = update_optimal_solution(s, best_solution_noisy_10, demand, p)
        unperturbed_prediction = predict_demand(best_solution_noisy_10, demand, p)

    # Add perturbations at different noise levels
    for noise_level in noise_levels:
        noisy_demand = add_noise_to_demand(demand, noise_level)
        Q_noisy = construct_QUBO_matrix(noisy_demand, p, penalty_weight)
        solution_noisy = solve_qubo_with_simulated_annealing(Q_noisy)

        if len(solution_noisy) == 0:
            print(f"No solution found for noise level {noise_level * 100:.1f}%")
            predictions_with_noise.append(None)
        else:
            best_solution_noisy = solution_noisy[0]
            for s in solution_noisy[1:]:
                best_solution_noisy = update_optimal_solution(s, best_solution_noisy, noisy_demand, p)
            prediction_noisy = predict_demand(best_solution_noisy, noisy_demand, p)
            predictions_with_noise.append(prediction_noisy)

    # Visualize prediction results under different noise levels
    visualize_predictions(demand, predictions_with_noise, noise_levels, unperturbed_prediction)

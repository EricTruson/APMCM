import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from kaiwu.classical import SimulatedAnnealingOptimizer


def solve_qubo_with_simulated_annealing(Q):
    """
    使用 Kaiwu SDK 模拟退火求解器解决 QUBO 问题。
    :param Q: QUBO 矩阵
    :return: 最优解
    """
    optimizer = SimulatedAnnealingOptimizer(
        initial_temperature=5000,  # 初始温度
        alpha=0.995,  # 降温速率
        cutoff_temperature=0.1,  # 截止温度
        iterations_per_t=100,  # 每个温度的迭代次数
        size_limit=50  # 输出解的数量
    )
    solution = optimizer.solve(Q)
    return solution


def predict_demand(optimal_solution, demand, p):
    """
    根据优化解预测下一个月的需求。
    :param optimal_solution: 模型参数解
    :param demand: 历史需求数据
    :param p: AR 模型阶数
    :return: 预测值
    """
    c = optimal_solution[-1]  # 常数项
    phi = optimal_solution[:-1]  # 自回归系数，去除常数项
    prediction = c + sum(phi[i] * demand[-(i + 1)] for i in range(p))
    return max(0, round(prediction))  # 确保预测值为非负整数


def update_optimal_solution(current_solution, best_solution, demand, p, lower_bound=9000, upper_bound=10000,
                            tolerance=100):
    """
    比较当前解和最优解，更新最优解（确保预测需求在合理范围内）。
    :param current_solution: 当前解
    :param best_solution: 当前最优解
    :param demand: 历史需求数据
    :param p: AR 模型阶数
    :param lower_bound: 需求的下限
    :param upper_bound: 需求的上限
    :param tolerance: 容忍的浮动范围
    :return: 更新后的最优解
    """
    current_prediction = predict_demand(current_solution, demand, p)
    best_prediction = predict_demand(best_solution, demand, p)

    # 如果当前预测在有效范围内，并且比最优解更优（即接近目标范围）
    if lower_bound - tolerance <= current_prediction <= upper_bound + tolerance:
        if abs(current_prediction - (lower_bound + upper_bound) / 2) < abs(
                best_prediction - (lower_bound + upper_bound) / 2):
            return current_solution  # 更新最优解

    return best_solution  # 保持原来的最优解


def construct_QUBO_matrix(demand, p, penalty_weight=1e3):
    """
    构建 QUBO 矩阵，用于解决 AR 模型参数优化问题。
    :param demand: 历史需求数据列表
    :param p: AR 模型阶数
    :param penalty_weight: 罚函数权重
    :return: QUBO 矩阵
    """
    T = len(demand)  # 数据长度
    n = p + 1  # 决策变量个数（p 个自回归系数 + 常数项）
    Q = np.zeros((n, n))

    # 构建目标函数中的二次项
    for t in range(p, T):
        for i in range(p):
            for j in range(p):
                Q[i, j] += demand[t - i - 1] * demand[t - j - 1]

        # 自回归系数与常数项的交互
        for i in range(p):
            Q[i, -1] -= 2 * demand[t] * demand[t - i - 1]

        Q[-1, -1] += 1  # 常数项的二次项

    # 加入罚函数（如对参数范围的约束）
    for i in range(n):
        Q[i, i] += penalty_weight

    return Q


def add_noise_to_demand(demand, noise_level=0.01):
    """
    为历史需求数据添加噪声。
    :param demand: 原始需求数据
    :param noise_level: 噪声幅度，默认值为 1%。
    :return: 添加噪声后的需求数据
    """
    noisy_demand = [d + np.random.uniform(-noise_level * d, noise_level * d) for d in demand]
    return noisy_demand


def visualize_predictions(original_demand, predictions, noise_levels, unperturbed_prediction):
    """
    可视化预测结果及模型的鲁棒性分析。
    :param original_demand: 原始需求数据
    :param predictions: 不同噪声水平下的预测结果
    :param noise_levels: 对应的噪声水平
    :param unperturbed_prediction: 未干扰的预测值
    """
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")

    # 原始需求数据
    plt.plot(range(1, len(original_demand) + 1), original_demand, label="Original Demand", marker="o")

    # 绘制不同噪声水平下的预测
    for noise_level, pred in zip(noise_levels, predictions):
        plt.plot(len(original_demand) + 1, pred, marker="x", label=f"Prediction (Noise: {noise_level * 100:.1f}%)")

    # 绘制10月未干扰预测点
    plt.plot(len(original_demand) + 1, unperturbed_prediction, marker="*", color="red", label="October (Unperturbed)")

    # 美化图表
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    plt.xlabel("Time (Month)")
    plt.ylabel("Demand")
    plt.title("Demand Predictions with Different Noise Levels")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # 原始历史需求数据
    demand = [9000, 9400, 9594, 9859, 9958, 10043, 10309, 10512, 10588]

    # 参数设置
    p = 9  # AR 模型阶数
    penalty_weight = 1e3  # 默认罚函数权重

    # 基于不同噪声水平进行鲁棒性分析
    noise_levels = [0.05, 0.08]  # 去掉1.0%，将2%改为8%，5%保持不变
    predictions_with_noise = []

    # 添加一个未干扰的10月预测点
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

    # 添加不同噪声水平的干扰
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

    # 可视化不同噪声水平下的预测结果（去掉第二张图）
    visualize_predictions(demand, predictions_with_noise, noise_levels, unperturbed_prediction)

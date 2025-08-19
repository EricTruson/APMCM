import numpy as np
from kaiwu.classical import SimulatedAnnealingOptimizer


# 构建 QUBO 矩阵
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


# 使用 Kaiwu SDK 的模拟退火算法求解 QUBO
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


# 根据最优解预测需求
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


# 更新最优解比较过程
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

    # 如果当前预测在有效范围内，并且比最优解更优
    if lower_bound - tolerance <= current_prediction <= upper_bound + tolerance:
        if abs(current_prediction - (lower_bound + upper_bound) / 2) < abs(
                best_prediction - (lower_bound + upper_bound) / 2):
            return current_solution  # 更新最优解

    return best_solution  # 保持原来的最优解


# 主程序
if __name__ == "__main__":
    # 历史需求数据
    demand = [9000, 9400, 9594, 9859, 9958, 10043, 10309, 10512, 10588]

    # 参数设置
    p = 9  # AR 模型阶数

    # 构建 QUBO 矩阵
    Q = construct_QUBO_matrix(demand, p)
    print("QUBO 矩阵:\n", Q)

    # 使用模拟退火求解
    try:
        solution = solve_qubo_with_simulated_annealing(Q)
        print("求解结果:\n", solution)

        # 初始化最优解为第一个解
        best_solution = solution[0]  # 最优解
        print("初始最优解:", best_solution)

        # 对每个解进行比较和更新最优解
        for s in solution[1:]:
            best_solution = update_optimal_solution(s, best_solution, demand, p)

        # 最终预测十月需求
        predicted_demand = predict_demand(best_solution, demand, p)
        print("预测的十月需求:", predicted_demand)

    except Exception as e:
        print(f"求解失败: {e}")

import numpy as np
from scipy.optimize import minimize


def main():
    print("=" * 60)
    print("ЗАДАНИЕ 2: Игра Штакельберга — защита сети")
    print("=" * 60)

    nodes = ['Web', 'DB', 'Auth', 'API', 'Storage', 'Admin']
    n = len(nodes)

    v = np.array([80, 100, 90, 70, 85, 95], dtype=float)
    c = np.array([20, 30, 25, 15, 20, 35], dtype=float)
    p_def = np.array([0.1, 0.05, 0.08, 0.12, 0.10, 0.04], dtype=float)
    p_no_def = np.array([0.8, 0.9, 0.85, 0.75, 0.80, 0.95], dtype=float)

    budget = 80.0

    print(f"\nУзлы сети: {nodes}")
    print(f"Бюджет защитника: {budget}")
    header = f"\n{'Узел':<10} {'V':>6} {'C':>6} {'P_def':>8} {'P_no_def':>10}"
    print(header)
    for i in range(n):
        row = f"{nodes[i]:<10} {v[i]:>6.0f} {c[i]:>6.0f}"
        row += f" {p_def[i]:>8.2f} {p_no_def[i]:>10.2f}"
        print(row)

    def defender_objective(x):
        damage = v * (x * p_def + (1 - x) * p_no_def)
        return np.max(damage)

    x0 = np.minimum(1.0, budget / (n * c))

    constraints = {'type': 'ineq', 'fun': lambda x: budget - np.dot(c, x)}
    bounds_opt = [(0, 1)] * n

    result = minimize(defender_objective, x0, method='SLSQP',
                      bounds=bounds_opt, constraints=constraints,
                      options={'ftol': 1e-9, 'maxiter': 1000})

    x_opt = result.x
    damage_opt = v * (x_opt * p_def + (1 - x_opt) * p_no_def)
    attacker_target = np.argmax(damage_opt)
    expected_damage = np.max(damage_opt)
    budget_used = np.dot(c, x_opt)

    print(f"\nОптимальная стратегия защитника:")
    print(f"{'Узел':<10} {'Вер. защиты':>12} {'Ожид. ущерб':>12}")
    for i in range(n):
        print(f"{nodes[i]:<10} {x_opt[i]:>12.4f} {damage_opt[i]:>12.4f}")

    print(f"\nИспользованный бюджет: {budget_used:.2f} / {budget:.2f}")
    print(f"Цель атакующего: {nodes[attacker_target]}")
    print(f"Ожидаемый ущерб (равновесие Штакельберга): "
          f"{expected_damage:.4f}")

    damage_no_def = v * p_no_def
    max_damage_no_def = np.max(damage_no_def)
    print(f"\nОжидаемый ущерб без защиты (худший случай): "
          f"{max_damage_no_def:.4f}")
    reduction = (1 - expected_damage / max_damage_no_def) * 100
    print(f"Снижение ущерба: {reduction:.1f}%")


if __name__ == '__main__':
    main()

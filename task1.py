import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog


def main():
    print("=" * 60)
    print("ЗАДАНИЕ 1: Метод Брауна-Робинсона")
    print("=" * 60)

    np.random.seed(42)
    n, m = 12, 15
    a = np.random.randint(-100, 101, size=(n, m))
    print(f"Платёжная матрица A размером {n}x{m} сгенерирована.")
    print("\nПлатёжная матрица A:")
    print(a)

    NUM_ITER = 5000

    row_counts = np.zeros(n)
    col_counts = np.zeros(m)

    row_choice = np.random.randint(n)
    col_choice = np.random.randint(m)
    row_counts[row_choice] += 1
    col_counts[col_choice] += 1

    lower_prices = []
    upper_prices = []

    for t in range(1, NUM_ITER + 1):
        row_gains = a @ col_counts
        col_gains = row_counts @ a

        lower = np.min(col_gains) / t
        upper = np.max(row_gains) / t

        lower_prices.append(lower)
        upper_prices.append(upper)

        row_choice = np.argmax(row_gains)
        col_choice = np.argmin(col_gains)
        row_counts[row_choice] += 1
        col_counts[col_choice] += 1

    p = row_counts / row_counts.sum()
    q = col_counts / col_counts.sum()
    game_value_br = (lower_prices[-1] + upper_prices[-1]) / 2

    print(f"\nМетод Брауна-Робинсона ({NUM_ITER} итераций):")
    print(f"  Нижняя цена игры:  {lower_prices[-1]:.4f}")
    print(f"  Верхняя цена игры: {upper_prices[-1]:.4f}")
    print(f"  Цена игры (среднее): {game_value_br:.4f}")
    print(f"  Стратегия игрока 1 (топ-3): {np.argsort(p)[-3:][::-1]}")
    print(f"  Стратегия игрока 2 (топ-3): {np.argsort(q)[-3:][::-1]}")

    c_lp = np.zeros(n + 1)
    c_lp[-1] = -1

    a_ub = np.hstack([-a.T, np.ones((m, 1))])
    b_ub = np.zeros(m)

    a_eq = np.ones((1, n + 1))
    a_eq[0, -1] = 0
    b_eq = np.array([1.0])

    bounds = [(0, None)] * n + [(None, None)]

    res = linprog(c_lp, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    game_value_lp = res.x[-1]
    p_lp = res.x[:n]
    print(f"\nМетод линейного программирования (scipy):")
    print(f"  Цена игры: {game_value_lp:.4f}")
    diff = abs(game_value_br - game_value_lp)
    print(f"  Разница с Брауна-Робинсона: {diff:.4f}")

    iters = np.arange(1, NUM_ITER + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(iters, lower_prices, label='Нижняя цена (v_lower)',
             color='blue', lw=1)
    plt.plot(iters, upper_prices, label='Верхняя цена (v_upper)',
             color='red', lw=1)
    plt.axhline(game_value_lp, color='green', linestyle='--',
                label=f'Цена игры (LP) = {game_value_lp:.2f}')
    plt.xlabel('Итерация')
    plt.ylabel('Цена игры')
    plt.title('Сходимость метода Брауна-Робинсона')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('task1_convergence.png', dpi=100)
    plt.show()
    print("График сохранён: task1_convergence.png")


if __name__ == '__main__':
    main()

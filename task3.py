import numpy as np
import matplotlib.pyplot as plt


def main():
    print("=" * 60)
    print("ЗАДАНИЕ 3: Дерево решений — Feature Release")
    print("=" * 60)

    tree = {
        'Быстрый релиз': {
            'Стабильная нагрузка': (0.5, {
                'Успех':           (0.7, 200),
                'Частичный успех': (0.2, 50),
                'Провал':          (0.1, -150),
            }),
            'Пиковая нагрузка': (0.3, {
                'Успех':           (0.4, 150),
                'Частичный успех': (0.3, 20),
                'Провал':          (0.3, -200),
            }),
            'Сбой зависимости': (0.2, {
                'Успех':           (0.1, 100),
                'Частичный успех': (0.3, -30),
                'Провал':          (0.6, -300),
            }),
        },
        'Тестирование': {
            'Стабильная нагрузка': (0.5, {
                'Успех':           (0.8, 160),
                'Частичный успех': (0.15, 40),
                'Провал':          (0.05, -80),
            }),
            'Пиковая нагрузка': (0.3, {
                'Успех':           (0.6, 120),
                'Частичный успех': (0.25, 10),
                'Провал':          (0.15, -100),
            }),
            'Сбой зависимости': (0.2, {
                'Успех':           (0.3, 80),
                'Частичный успех': (0.4, -10),
                'Провал':          (0.3, -150),
            }),
        },
        'Отмена': {
            'Стабильная нагрузка': (0.5, {
                'Успех':           (0.0, 0),
                'Частичный успех': (0.0, 0),
                'Провал':          (1.0, -50),
            }),
            'Пиковая нагрузка': (0.3, {
                'Успех':           (0.0, 0),
                'Частичный успех': (0.0, 0),
                'Провал':          (1.0, -50),
            }),
            'Сбой зависимости': (0.2, {
                'Успех':           (0.0, 0),
                'Частичный успех': (0.0, 0),
                'Провал':          (1.0, -50),
            }),
        },
    }

    print("\nСтруктура дерева решений:")
    for strategy, envs in tree.items():
        print(f"\n{strategy}:")
        for env, (p_env, outcomes) in envs.items():
            print(f"  {env} (p={p_env}):")
            for result, (p_res, payoff) in outcomes.items():
                print(f"    {result}: p={p_res}, выплата={payoff}")

    print(f"\n{'Стратегия':<20} {'EMV':>10} {'σ (риск)':>12} {'EMV/σ':>10}")
    print("-" * 55)

    results = {}
    for strategy, envs in tree.items():
        all_outcomes = []
        all_probs = []

        for env, (p_env, outcomes) in envs.items():
            for result, (p_res, payoff) in outcomes.items():
                joint_prob = p_env * p_res
                all_outcomes.append(payoff)
                all_probs.append(joint_prob)

        all_outcomes = np.array(all_outcomes)
        all_probs = np.array(all_probs)

        emv = np.dot(all_probs, all_outcomes)
        variance = np.dot(all_probs, (all_outcomes - emv) ** 2)
        sigma = np.sqrt(variance)
        ratio = emv / sigma if sigma > 0 else float('inf')

        results[strategy] = {'emv': emv, 'sigma': sigma, 'ratio': ratio}
        ratio_str = f"{ratio:.4f}" if sigma > 0 else "N/A"
        print(f"{strategy:<20} {emv:>10.2f} {sigma:>12.2f} {ratio_str:>10}")

    candidates = {s: v for s, v in results.items() if v['sigma'] > 0}
    best = max(candidates, key=lambda s: candidates[s]['ratio'])
    print(f"\nОптимальная стратегия (по EMV/σ): '{best}'")
    print(f"  EMV = {results[best]['emv']:.2f}, "
          f"σ = {results[best]['sigma']:.2f}")

    strategies = list(results.keys())
    emvs = [results[s]['emv'] for s in strategies]
    sigmas = [results[s]['sigma'] for s in strategies]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['green' if s == best else 'steelblue' for s in strategies]
    bars = ax.bar(strategies, emvs, color=colors, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(strategies, sigmas, 'ro-', label='σ (риск)', lw=2)
    ax.set_ylabel('EMV (ожидаемая стоимость)')
    ax2.set_ylabel('σ (риск)')
    ax.set_title('Дерево решений: EMV и риск по стратегиям')
    ax.legend(['EMV'], loc='upper left')
    ax2.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('task3_decision_tree.png', dpi=100)
    plt.show()
    print("График сохранён: task3_decision_tree.png")


if __name__ == '__main__':
    main()

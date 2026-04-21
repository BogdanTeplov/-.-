import numpy as np
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt


# 1. Задаємо нашу цільову функцію (Функція Леві)
def fitness_function(x):
    n = len(x)
    # y_i розраховується через x_i
    y = 1 + 0.25 * (x + 1)

    # Розбиваємо формулу на частини
    term1 = 10 * (np.sin(np.pi * y[0]) ** 2)

    # Сума від i=0 до n-2
    term_sum = np.sum(((y[:-1] - 1) ** 2) * (1 + 10 * (np.sin(np.pi * y[1:]) ** 2)))

    term3 = (y[-1] - 1) ** 2

    # Загальний результат
    return (np.pi / n) * (term1 + term_sum + term3)


n_dimensions = 32
# Межі для кожного з 32 генів від -10 до 10
bounds = [(-10.0, 10.0) for _ in range(n_dimensions)]

# Масив для збереження кращого результату в кожному поколінні
history_best_fitness = []


# Функція зворотного виклику (зберігає дані після кожного покоління)
def callback_generation(xk, convergence):
    best_current_value = fitness_function(xk)
    history_best_fitness.append(best_current_value)


print("Запуск еволюційного алгоритму... Зачекайте.")

result = differential_evolution(
    fitness_function,
    bounds,
    strategy='best1bin',  # Стратегія мутації
    popsize=15,  # Розмір популяції (15 * 32 = 480 особин)
    maxiter=1000,  # Максимальна кількість поколінь
    tol=1e-7,  # Точність (критерій зупинки)
    callback=callback_generation,
    seed=42  # Для відтворюваності результатів
)

print("-" * 40)
print(f"Знайдений мінімум функції (Fitness): {result.fun:.10f}")
print(f"Покоління, в якому знайдена найкраща хромосома: {result.nit}")
print("-" * 40)
print(f"Частина найкращої хромосоми (перші 5 значень x):\n{result.x[:5]}")

# Побудова графіка
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(history_best_fitness) + 1), history_best_fitness, color='blue', linewidth=2)
plt.title('Графік збіжності Диференціальної еволюції')
plt.xlabel('Номер покоління')
plt.ylabel('Найкраще значення функції (Мінімум)')
plt.yscale('log')  # Логарифмічна шкала
plt.grid(True)
plt.show()
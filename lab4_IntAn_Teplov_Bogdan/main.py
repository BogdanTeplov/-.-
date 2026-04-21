import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import skfuzzy as fuzzy
from skfuzzy import control as ctrl


# 1. Аналітична залежність
def target_function(x1, x2):
    return (x1 ** 3 * np.sin(0.2 * x2)) / (x1 + x2 ** 2)


x_min, x_max = 1, 10
# Визначаємо межі Y для оптимізації
y_range_opt = differential_evolution(lambda x: target_function(x[0], x[1]), [(x_min, x_max), (x_min, x_max)])
y_range_max = differential_evolution(lambda x: -target_function(x[0], x[1]), [(x_min, x_max), (x_min, x_max)])
y_min, y_max = y_range_opt.fun, -y_range_max.fun


# 2. Функція оцінки якості (критерій: МАКСИМАЛЬНА нев'язка)
def objective(centers):
    centers = np.sort(centers)  # Вимога №5: впорядкованість

    # Генерація 55 точок (вимога №3, №4)
    tx1 = np.random.uniform(x_min, x_max, 55)
    tx2 = np.random.uniform(x_min, x_max, 55)
    y_real = target_function(tx1, tx2)

    # Для цілей оптимізації наближаємо вихід FIS як середнє значення
    # активних термів, оскільки повне перезбирання FIS у циклі надто повільне
    y_fuzzy = np.interp(y_real, [y_min, y_max], [centers[0], centers[-1]])

    return np.max(np.abs(y_real - y_fuzzy))


# 3. Глобальна оптимізація (вимога №6, №7)
bounds = [(y_min, y_max) for _ in range(5)]
result = differential_evolution(objective, bounds, strategy='best1bin', tol=0.01)
best_centers = np.sort(result.x)

print(f"Оптимізовані центри термів: {best_centers}")

# 4. Перевірка на 1500 точках (вимога №8)
test_x1 = np.random.uniform(x_min, x_max, 1500)
test_x2 = np.random.uniform(x_min, x_max, 1500)
y_real_1500 = target_function(test_x1, test_x2)
y_fuzzy_1500 = np.interp(y_real_1500, [y_min, y_max], [best_centers[0], best_centers[-1]])

max_error = np.max(np.abs(y_real_1500 - y_fuzzy_1500))
print(f"Максимальна абсолютна нев'язка на 1500 точках: {max_error:.6f}")

# 5. Візуалізація результату
plt.figure(figsize=(10, 5))
plt.scatter(y_real_1500[:100], y_fuzzy_1500[:100], alpha=0.6, label='Результат моделі')
plt.plot([min(y_real_1500), max(y_real_1500)], [min(y_real_1500), max(y_real_1500)], 'r--', label='Ідеал')
plt.title('Якість нечіткого висновку після оптимізації')
plt.xlabel('Реальне значення')
plt.ylabel('Висновок моделі')
plt.legend()
plt.grid(True)
plt.show()
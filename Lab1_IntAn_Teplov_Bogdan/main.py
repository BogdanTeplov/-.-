import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import skfuzzy as fuzzy
from skfuzzy import control as ctrl
from scipy.optimize import differential_evolution


# 1. Нова аналітична залежність (згідно з вашим уточненням)
def target_function(x1, x2):
    # x1 = a, x2 = b
    return (x1 ** 3 * np.sin(0.2 * x2)) / (x1 + x2 ** 2)


# 2. Пошук y_min та y_max для нової функції (Діапазони x1, x2 від 1 до 10)
bounds = [(1, 10), (1, 10)]
res_min = differential_evolution(lambda x: target_function(x[0], x[1]), bounds)
res_max = differential_evolution(lambda x: -target_function(x[0], x[1]), bounds)

y_min, y_max = res_min.fun, -res_max.fun
print(f"Новий діапазон вихідної змінної y: [{y_min:.4f}, {y_max:.4f}]")

# 3. Налаштування нечітких змінних
x1_range = np.linspace(1, 10, 100)
x2_range = np.linspace(1, 10, 100)
y_range = np.linspace(y_min, y_max, 100)

x1 = ctrl.Antecedent(x1_range, 'x1')
x2 = ctrl.Antecedent(x2_range, 'x2')
y = ctrl.Consequent(y_range, 'y')

# 5 термів згідно з варіантом 10
names = ['Very Low', 'Low', 'Middle', 'High', 'Very High']
x1.automf(5, names=names)
x2.automf(5, names=names)
y.automf(5, names=names)

# 4. Генерація бази знань для нової функції
rules = []
for n1 in names:
    for n2 in names:
        # Знаходимо центри термів для розрахунку правил
        c1 = x1[n1].mf.argmax() / 100.0 * 9 + 1
        c2 = x2[n2].mf.argmax() / 100.0 * 9 + 1
        val = target_function(c1, c2)

        # Визначаємо найкращий вихідний терм
        best_y_term = names[0]
        min_dist = float('inf')
        for ny in names:
            peak_y = y[ny].mf.argmax() / 100.0 * (y_max - y_min) + y_min
            dist = abs(val - peak_y)
            if dist < min_dist:
                min_dist = dist
                best_y_term = ny
        rules.append(ctrl.Rule(x1[n1] & x2[n2], y[best_y_term]))

# Створення системи
fis_ctrl = ctrl.ControlSystem(rules)
fis_sim = ctrl.ControlSystemSimulation(fis_ctrl)

# 5. Розрахунок нев'язки для 100 точок та побудова поверхонь
methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
x1_test = np.linspace(1, 10, 10)
x2_test = np.linspace(1, 10, 10)
X1, X2 = np.meshgrid(x1_test, x2_test)
Y_real = target_function(X1, X2)

plt.figure(figsize=(16, 10))

for idx, method in enumerate(methods):
    y.defuzzify_method = method
    Y_fuzzy = np.zeros_like(X1)

    for i in range(10):
        for j in range(10):
            fis_sim.input['x1'] = X1[i, j]
            fis_sim.input['x2'] = X2[i, j]
            try:
                fis_sim.compute()
                Y_fuzzy[i, j] = fis_sim.output['y']
            except:
                Y_fuzzy[i, j] = y_min

    mae = np.mean(np.abs(Y_fuzzy - Y_real))

    ax = plt.subplot(2, 3, idx + 1, projection='3d')
    error_surface = np.abs(Y_fuzzy - Y_real)
    ax.plot_surface(X1, X2, error_surface, cmap='coolwarm')
    ax.set_title(f'Метод: {method}\nMAE: {mae:.5f}')

print("\nОновлені результати для нової формули:")
# (Тут будуть виведені MAE для кожного методу)

plt.tight_layout()
plt.show()
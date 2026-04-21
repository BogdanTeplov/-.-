import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzzy
from skfuzzy import control as ctrl
from scipy.optimize import differential_evolution
import random


# 1. Ваша аналітична залежність
def target_function(x1, x2):
    return (x1 ** 3 * np.sin(0.2 * x2)) / (x1 + x2 ** 2)


# 2. Знаходження діапазону Y
x_min, x_max = 1, 10
bounds = [(x_min, x_max), (x_min, x_max)]
res_min = differential_evolution(lambda x: target_function(x[0], x[1]), bounds)
res_max = differential_evolution(lambda x: -target_function(x[0], x[1]), bounds)
y_min, y_max = res_min.fun, -res_max.fun

# 3. Налаштування нечітких змінних
x1 = ctrl.Antecedent(np.linspace(x_min, x_max, 100), 'x1')
x2 = ctrl.Antecedent(np.linspace(x_min, x_max, 100), 'x2')
y = ctrl.Consequent(np.linspace(y_min, y_max, 100), 'y')

names = ['Very Low', 'Low', 'Middle', 'High', 'Very High']
x1.automf(5, names=names)
x2.automf(5, names=names)
y.automf(5, names=names)

y.defuzzify_method = 'centroid'

# 4. Генерація всіх 25 правил
all_rules = []
for n1 in names:
    for n2 in names:
        # Обчислюємо значення функції для центрів термів
        c1 = x1[n1].mf.argmax() / 100.0 * 9 + 1
        c2 = x2[n2].mf.argmax() / 100.0 * 9 + 1
        val = target_function(c1, c2)

        # Знаходимо найближчий терм виходу Y
        best_y = names[0]
        min_d = float('inf')
        for ny in names:
            peak_y = y[ny].mf.argmax() / 100.0 * (y_max - y_min) + y_min
            if abs(val - peak_y) < min_d:
                min_d = abs(val - peak_y)
                best_y = ny
        all_rules.append(ctrl.Rule(x1[n1] & x2[n2], y[best_y]))

# 5. Підготовка правил
random.shuffle(all_rules)
# Гарантуємо, що почнемо з 5 правил, як того вимагає завдання (вимога №6)
start_rules = all_rules[:5]
remaining_rules = all_rules[5:]

# 6. Генерація 100 тестових точок
test_x1 = np.random.uniform(x_min, x_max, 100)
test_x2 = np.random.uniform(x_min, x_max, 100)
y_real = target_function(test_x1, test_x2)

# 7. Експеримент: поступове додавання правил
rule_counts = []
mae_values = []
current_rules = start_rules.copy()

print("Проведення експерименту...")
while len(current_rules) <= 25:
    fis_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(current_rules))

    y_fuzzy = []
    for j in range(100):
        fis_sim.input['x1'] = test_x1[j]
        fis_sim.input['x2'] = test_x2[j]

        try:
            fis_sim.compute()
            y_fuzzy.append(fis_sim.output['y'])
        except:
            # Якщо правило для точки відсутнє, видаємо значення за замовчуванням
            y_fuzzy.append(y_min)

    rule_counts.append(len(current_rules))
    mae_values.append(np.mean(np.abs(np.array(y_fuzzy) - y_real)))

    if remaining_rules:
        current_rules.append(remaining_rules.pop(0))
    else:
        break

# 8. Вивід графіка
plt.figure(figsize=(10, 6))
plt.plot(rule_counts, mae_values, 'ro-', linewidth=2)
plt.title('Крива навчання (залежність похибки від кількості правил)')
plt.xlabel('Кількість правил')
plt.ylabel('Середня абсолютна нев\'язка (MAE)')
plt.grid(True)
plt.show()

print("\nРезультати навчання:")
for c, m in zip(rule_counts, mae_values):
    print(f"Правил: {c:<3} | MAE: {m:.6f}")
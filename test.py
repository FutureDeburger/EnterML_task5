import matplotlib.pyplot as plt
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score, classification_report


def divided_into_classes(dimension, classes):
    class_1 = []
    class_2 = []

    for a, b in zip(dimension, classes):
        if b == 1:
            class_1.append(a)
        if b == -1:
            class_2.append(a)

    return class_1, class_2


def div_into_x_y(my_class):
    x_s = []
    for _ in my_class:
        x_s.append(_[0])

    y_s = []
    for _ in my_class:
        y_s.append(_[1])

    return x_s, y_s


def plot_decision_boundary(clf, X, y, class1, class2):
    # Создаем сетку для построения границы
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    # Прогнозируем для всех точек сетки
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Создаем график
    plt.figure(figsize=(10, 8))

    # Отображаем разделяющую линию и поля
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.contour(xx, yy, Z, colors='black', linewidths=1, alpha=0.5)

    # Отображаем опорные векторы
    plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
                s=100, facecolors='none', edgecolors='black',
                label='Опорные векторы')

    # Отображаем точки классов
    x_1, y_1 = div_into_x_y(class1)
    x_2, y_2 = div_into_x_y(class2)

    plt.scatter(x_1, y_1, c='blue', marker='^', label='Класс 1', s=50)
    plt.scatter(x_2, y_2, c='red', marker='D', label='Класс -1', s=50)

    plt.xlabel('Признак 1')
    plt.ylabel('Признак 2')
    plt.title('Линейный метод опорных векторов')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # вариант 10
    data_x = [(3.0, 4.9), (2.7, 3.9), (3.0, 5.5), (2.6, 4.0), (2.9, 4.3), (3.1, 5.1), (2.2, 4.5), (2.3, 3.3),
              (2.7, 5.1), (3.3, 5.7), (2.8, 5.1), (2.8, 4.9), (2.5, 4.5), (2.8, 4.7), (3.2, 4.7), (3.2, 5.7),
              (2.8, 6.1), (3.6, 6.1), (2.8, 4.8), (2.9, 4.5), (3.1, 4.9), (2.3, 4.4), (3.3, 6.0), (2.6, 5.6),
              (3.0, 4.4), (2.9, 4.7), (2.8, 4.0), (2.5, 5.8), (2.4, 3.3), (2.8, 6.7), (3.0, 5.1), (2.3, 4.0),
              (3.1, 5.5), (2.8, 4.8), (2.7, 5.1), (2.5, 4.0), (3.1, 4.4), (3.8, 6.7), (3.1, 5.6), (3.1, 4.7),
              (3.0, 5.8), (3.0, 5.2), (3.0, 4.5), (2.7, 4.9), (3.0, 6.6), (2.9, 4.6), (3.0, 4.6), (2.6, 3.5),
              (2.7, 5.1), (2.5, 5.0), (2.0, 3.5), (3.2, 5.9), (2.5, 5.0), (3.4, 5.6), (3.4, 4.5), (3.2, 5.3),
              (2.2, 4.0), (2.2, 5.0), (3.3, 4.7), (2.7, 4.1), (2.4, 3.7), (3.0, 4.2), (3.2, 6.0), (3.0, 4.2),
              (3.0, 4.5), (2.7, 4.2), (2.5, 3.0), (2.8, 4.6), (2.9, 4.2), (3.1, 5.4), (2.5, 4.9), (3.2, 5.1),
              (2.8, 4.5), (2.8, 5.6), (3.4, 5.4), (2.7, 3.9), (3.0, 6.1), (3.0, 5.8), (3.0, 4.1), (2.5, 3.9),
              (2.4, 3.8), (2.6, 4.4), (2.9, 3.6), (3.3, 5.7), (2.9, 5.6), (3.0, 5.2), (3.0, 4.8), (2.7, 5.3),
              (2.8, 4.1), (2.8, 5.6), (3.2, 4.5), (3.0, 5.9), (2.9, 4.3), (2.6, 6.9), (2.8, 5.1), (2.9, 6.3),
              (3.2, 4.8), (3.0, 5.5), (3.0, 5.0), (3.8, 6.4)]

    data_y = [1, -1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, 1, -1, 1,
              1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1,
              -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, -1, 1, -1,
              1, -1, 1, 1, 1, -1, 1, -1, 1]

    # Разделение на обучающую и тестовую выборки
    class1, class2 = divided_into_classes(data_x, data_y)

    # Используем все данные для обучения (как в задании)
    X_train = np.array(data_x)
    y_train = np.array(data_y)

    # Создаем и обучаем линейный SVM классификатор
    clf = svm.SVC(kernel='linear', C=1.0)
    clf.fit(X_train, y_train)

    # Прогнозируем на тех же данных
    y_pred = clf.predict(X_train)

    # Вычисляем точность и ошибки
    accuracy = accuracy_score(y_train, y_pred)
    misclassified = (y_train != y_pred).sum()
    misclassified_percent = (misclassified / len(y_train)) * 100

    print("=" * 50)
    print("РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ")
    print("=" * 50)
    print(f"Общее количество объектов: {len(y_train)}")
    print(f"Количество неверных классификаций: {misclassified}")
    print(f"Процент неверных классификаций: {misclassified_percent:.2f}%")
    print(f"Точность классификации: {accuracy * 100:.2f}%")
    print("\nПодробный отчет:")
    print(classification_report(y_train, y_pred, target_names=['Класс -1', 'Класс 1']))

    # Параметры разделяющей линии
    w = clf.coef_[0]
    b = clf.intercept_[0]
    print(f"\nПараметры разделяющей линии:")
    print(f"w = {w}")
    print(f"b = {b}")
    print(f"Уравнение разделяющей линии: {w[0]:.3f}*x1 + {w[1]:.3f}*x2 + {b:.3f} = 0")

    # Визуализация
    plot_decision_boundary(clf, X_train, y_train, class1, class2)

    # Дополнительная визуализация с отображением неправильно классифицированных точек
    plt.figure(figsize=(10, 8))

    # Разделяющая линия
    x_plot = np.linspace(X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5, 100)
    y_plot = (-w[0] * x_plot - b) / w[1]
    plt.plot(x_plot, y_plot, 'k-', label='Разделяющая линия', linewidth=2)

    # Правильно классифицированные точки
    correct_mask = (y_train == y_pred)
    incorrect_mask = (y_train != y_pred)

    plt.scatter(X_train[correct_mask & (y_train == 1), 0], X_train[correct_mask & (y_train == 1), 1],
                c='blue', marker='^', label='Класс 1 (верно)', s=50)
    plt.scatter(X_train[correct_mask & (y_train == -1), 0], X_train[correct_mask & (y_train == -1), 1],
                c='red', marker='D', label='Класс -1 (верно)', s=50)

    # Неправильно классифицированные точки
    plt.scatter(X_train[incorrect_mask, 0], X_train[incorrect_mask, 1],
                c='black', marker='X', label='Ошибки классификации', s=100, linewidth=2)

    plt.xlabel('Признак 1')
    plt.ylabel('Признак 2')
    plt.title(f'Линейный SVM (Точность: {accuracy * 100:.2f}%)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
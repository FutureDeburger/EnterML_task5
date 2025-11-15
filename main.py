import matplotlib.pyplot as plt
import sklearn
import numpy as np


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

def plot_decision_line(clf, x_limits, ax):
    w = clf.coef_[0]
    b = clf.intercept_[0]

    x_plot = np.linspace(x_limits[0], x_limits[1], 100)
    y_plot = (-w[0] * x_plot - b) / w[1]

    ax.plot(x_plot, y_plot, 'k-', linewidth=2, label='Разделяющая линия')

    pass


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

    class1, class2 = divided_into_classes(data_x, data_y)
    # x_1, y_1 = div_into_x_y(class1)
    # x_2, y_2 = div_into_x_y(class2)
    # class1_teach = class1[:-10]
    # class2_teach = class2[:-10]
    # class1_test = class1[40:]
    # class2_test = class2[40:]


    x_1, y_1 = div_into_x_y(class1)
    x_2, y_2 = div_into_x_y(class2)

    # X_train = data_x
    # y_train = data_y

    X_train = data_x[:-20]
    y_train = data_y[:-20]
    X_test = data_x[-20:]
    y_test = data_y[-20:]

    model = sklearn.svm.SVC(kernel='linear', C=1.0)
    model.fit(X_train, y_train)
    # y_pred = model.predict(X_train)
    y_pred = model.predict(X_test)

    accuracy = (y_test == y_pred).sum() / len(y_test)
    misclassified = (y_test != y_pred).sum()

    print(f"Точность классификации: {accuracy * 100:.2f}%")
    print(f"Количество ошибок: {misclassified}")
    print(f"Процент ошибок: {(misclassified / len(y_test)) * 100:.2f}%")

    x_limits = [min(x_1 + x_2) - 0.5, max(x_1 + x_2) + 0.5]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(x_1, y_1, c='blue', marker='^', label='Класс 1', s=50)
    ax.scatter(x_2, y_2, c='red', marker='D', label='Класс -1', s=50)

    plot_decision_line(model, x_limits, ax)

    ax.grid(True)
    ax.legend()
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Метод опорных векторов')
    plt.tight_layout()
    plt.show()
"""Повторяемые сравнения по листингам практик 1, 2 и 4. Данные доступны офлайн."""
from sklearn.base import clone
from sklearn.datasets import load_digits, make_circles, make_moons
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from statistics import mean, pstdev


def evaluate(model, x, y, repeats=10):
    accuracy, f1 = [], []
    for seed in range(repeats):
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.3, random_state=seed, stratify=y
        )
        pred = clone(model).fit(x_train, y_train).predict(x_test)
        accuracy.append(accuracy_score(y_test, pred))
        f1.append(f1_score(y_test, pred))
    return mean(accuracy), pstdev(accuracy), mean(f1)


def compare(title, dataset, models):
    print(f"\n{title} | mean accuracy ± std | mean F1")
    for name, model in models.items():
        acc, std, f1 = evaluate(model, *dataset)
        print(f"{name:18s} {acc:.4f} ± {std:.4f}    {f1:.4f}")


def main():
    compare("Moons (1000)", make_moons(n_samples=1000, noise=0.2, random_state=42), {
        f"k = {k}": KNeighborsClassifier(n_neighbors=k) for k in (1, 5, 7, 15, 51, 101)
    })
    compare("Moons (400)", make_moons(n_samples=400, noise=0.2, random_state=42), {
        f"depth = {d}": DecisionTreeClassifier(max_depth=d, random_state=0)
        for d in (1, 3, 5, 10, None)
    })
    compare("Circles (400)", make_circles(n_samples=400, noise=0.2, factor=0.5, random_state=42), {
        "Tree": DecisionTreeClassifier(random_state=0),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(), n_estimators=100, max_samples=0.5,
            bootstrap=True, random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), n_estimators=200,
            learning_rate=1.0, random_state=42
        ),
    })
    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(x / 16, y, test_size=0.5, random_state=42)
    net = MLPClassifier(hidden_layer_sizes=(100, 100), alpha=0.1, max_iter=300, random_state=0)
    net.fit(x_train, y_train)
    print(f"\nDigits | MLP | single split | accuracy {net.score(x_test, y_test):.4f}")


if __name__ == "__main__":
    main()

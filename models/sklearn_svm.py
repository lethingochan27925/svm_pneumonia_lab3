import numpy as np
from sklearn.svm import LinearSVC
from utils.metrics import print_metrics


class SklearnSVM:
    def __init__(self, C=1.0, max_iter=2000):
        self.C      = C
        self._model = LinearSVC(C=C, max_iter=max_iter, random_state=42)

    def fit(self, X, y):
        print("\nAssignment 2 - sklearn LinearSVC")
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def decision_function(self, X):
        return self._model.decision_function(X)

    def evaluate(self, X, y, title=""):
        print_metrics(y, self.predict(X), title)

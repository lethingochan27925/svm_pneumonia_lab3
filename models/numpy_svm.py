import numpy as np
from utils.metrics import hinge_loss, print_metrics, accuracy, f1_score


class NumpySVM:
    def __init__(self, C=1.0, lr=1e-3, epochs=20, batch_size=64, decay=0.97):
        self.C          = C
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.decay      = decay
        self.w          = None
        self.b          = 0.0
        self.loss_history = []

    def _decision(self, X):
        return X @ self.w + self.b

    def _sgd_step(self, X_batch, y_batch, lr):
        labels  = np.where(y_batch == 1, 1.0, -1.0)
        scores  = self._decision(X_batch)
        violate = (labels * scores) < 1

        dw = self.w.copy()
        if violate.any():
            dw -= self.C * (labels[violate, None] * X_batch[violate]).mean(axis=0)
        db = -self.C * labels[violate].mean() if violate.any() else 0.0

        self.w -= lr * dw
        self.b -= lr * db

    def fit(self, X, y):
        n, d = X.shape
        rng  = np.random.default_rng(42)
        self.w = rng.normal(0, 1.0 / np.sqrt(d), size=d)
        self.b = 0.0
        self.loss_history = []
        lr = self.lr

        print("Assignment 1 - Numpy SVM")
        print("loss per epoch:")

        for epoch in range(1, self.epochs + 1):
            idx = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                Xb = X[idx[start:start+self.batch_size]]
                yb = y[idx[start:start+self.batch_size]]
                self._sgd_step(Xb, yb, lr)

            scores = self._decision(X)
            loss   = 0.5 * np.dot(self.w, self.w) + self.C * hinge_loss(y, scores)
            self.loss_history.append(loss)
            print(f"  epoch {epoch:>2}  {loss:.6f}")
            lr *= self.decay

        return self

    def predict(self, X):
        return np.where(self._decision(X) >= 0, 1, 0)

    def decision_function(self, X):
        return self._decision(X)

    def evaluate(self, X, y, title=""):
        print_metrics(y, self.predict(X), title)

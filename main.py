import argparse
import numpy as np
from utils          import load_dataset, StandardScaler
from utils.metrics  import accuracy, f1_score
from models         import NumpySVM, SklearnSVM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",      default="data")
    p.add_argument("--max_per_class", type=int, default=500)
    p.add_argument("--epochs",        type=int, default=30)
    p.add_argument("--C",             type=float, default=1.0)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--batch",         type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()

    (X_train, y_train), (X_test, y_test) = load_dataset(
        data_dir      = args.data_dir,
        max_per_class = args.max_per_class,
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Assignment 1
    numpy_svm = NumpySVM(C=args.C, lr=args.lr, epochs=args.epochs,
                         batch_size=args.batch, decay=0.97)
    numpy_svm.fit(X_train, y_train)
    numpy_svm.evaluate(X_test, y_test, title="assignment 1 - test")

    # Assignment 2
    sklearn_svm = SklearnSVM(C=args.C, max_iter=3000)
    sklearn_svm.fit(X_train, y_train)
    sklearn_svm.evaluate(X_test, y_test, title="assignment 2 - test")

    # So sanh
    p1 = numpy_svm.predict(X_test)
    p2 = sklearn_svm.predict(X_test)
    print("\ncomparison")
    print(f"  numpy   accuracy {accuracy(y_test, p1):.4f}  f1 {f1_score(y_test, p1):.4f}")
    print(f"  sklearn accuracy {accuracy(y_test, p2):.4f}  f1 {f1_score(y_test, p2):.4f}")


if __name__ == "__main__":
    main()

"""
utils/data_loader.py
Doc anh truc tiep tu folder data/train/ va data/test/.

Cau truc thu muc data/:
    data/
    ├── train/
    │   ├── NORMAL/      *.jpeg
    │   └── PNEUMONIA/   *.jpeg
    └── test/
        ├── NORMAL/      *.jpeg
        └── PNEUMONIA/   *.jpeg

Label: 0 = NORMAL, 1 = PNEUMONIA
KHONG dung val.
"""

import os
import numpy as np
from PIL import Image

IMG_SIZE  = 28
LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}


def load_split(split_dir: str, max_per_class: int = None) -> tuple:
    """
    Load tat ca anh trong mot split (train hoac test).

    Args:
        split_dir:     duong dan toi data/train hoac data/test
        max_per_class: gioi han so anh moi class

    Returns:
        X  ndarray (N, IMG_SIZE*IMG_SIZE)  float64 [0,1]
        y  ndarray (N,)                    int {0,1}
    """
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(
            f"Khong tim thay folder: {split_dir}\n"
            f"Hay dat folder train/ va test/ vao ben trong thu muc data/"
        )

    X_list, y_list = [], []

    for class_name, label in LABEL_MAP.items():
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Khong tim thay: {class_dir}")

        files = sorted([
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".jpeg", ".jpg", ".png"))
        ])

        if max_per_class is not None:
            files = files[:max_per_class]

        print(f"    [{class_name}] {len(files)} anh")

        skipped = 0
        for fname in files:
            fpath = os.path.join(class_dir, fname)
            try:
                img = Image.open(fpath).convert("L")            # greyscale
                img = img.resize((IMG_SIZE, IMG_SIZE))
                arr = np.array(img, dtype=np.float64) / 255.0   # [0,1]
                X_list.append(arr.flatten())                     # 784-dim
                y_list.append(label)
            except Exception:
                skipped += 1

        if skipped:
            print(f"      Bo qua {skipped} anh loi")

    X = np.array(X_list)
    y = np.array(y_list, dtype=int)
    return X, y


def load_dataset(data_dir: str = "data", max_per_class: int = None):
    """
    Load train va test truc tiep tu folder.
    KHONG dung validation.

    Args:
        data_dir:      thu muc chua train/ va test/ (mac dinh: "data")
        max_per_class: gioi han anh moi class (None = tat ca)

    Returns:
        (X_train, y_train), (X_test, y_test)
    """
    train_dir = os.path.join(data_dir, "train")
    test_dir  = os.path.join(data_dir, "test")

    print(f"\n{'='*55}")
    print(f" Loading dataset  (img={IMG_SIZE}x{IMG_SIZE}, max/class={max_per_class})")
    print(f" data_dir : {os.path.abspath(data_dir)}")
    print(f"{'='*55}")

    print("\n[TRAIN]")
    X_train, y_train = load_split(train_dir, max_per_class)
    print(f"  => {X_train.shape[0]} anh  "
          f"(NORMAL={int((y_train==0).sum())}, PNEUMONIA={int((y_train==1).sum())})")

    print("\n[TEST]")
    X_test, y_test = load_split(test_dir, max_per_class)
    print(f"  => {X_test.shape[0]} anh  "
          f"(NORMAL={int((y_test==0).sum())}, PNEUMONIA={int((y_test==1).sum())})")

    print(f"\n{'='*55}\n")
    return (X_train, y_train), (X_test, y_test)

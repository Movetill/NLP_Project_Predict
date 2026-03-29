# train.py
# -*- coding: utf-8 -*-

import os
import json
from datetime import datetime

from classifier_py3 import Classifier


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    train_path = os.path.join(base_dir, "data", "train_data.txt")
    test_path = os.path.join(base_dir, "data", "test_data.txt")
    model_dir = os.path.join(base_dir, "models", "demo_model_bow")
    output_dir = os.path.join(base_dir, "outputs")

    ensure_dir(model_dir)
    ensure_dir(output_dir)

    clf = Classifier()

    print("=" * 60)
    print("1. 加载训练数据")
    X_train, y_train = clf.load(train_path)
    print(f"训练样本数: {len(X_train)}")

    print("=" * 60)
    print("2. 训练模型")
    clf.fit(X_train, y_train, mode="SVC")

    print("=" * 60)
    print("3. 保存模型")
    clf.store(model_dir)

    print("=" * 60)
    print("4. 加载测试数据")
    X_test, y_test = clf.load(test_path)
    print(f"测试样本数: {len(X_test)}")

    print("=" * 60)
    print("5. 重新加载模型并评估")
    clf.preload(model_dir)
    clf.test(X_test, y_test)

    print("=" * 60)
    print("6. 单条预测示例")
    sample_text = "中国银行代理的基金交易手续费是多少？"
    result = clf.predict(sample_text)
    print(result)

    print("=" * 60)
    print("7. 保存实验记录")
    run_info = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_path": train_path,
        "test_path": test_path,
        "model_dir": model_dir,
        "model_type": "SVC",
        "note": "当前版本沿用 CountVectorizer + SVC，属于 Python3 迁移与项目化第一阶段。"
    }

    record_path = os.path.join(output_dir, "run_info.json")
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    print(f"实验记录已保存到: {record_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
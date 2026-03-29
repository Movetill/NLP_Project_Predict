# predict.py
# -*- coding: utf-8 -*-

import os
import argparse

from classifier_py3 import Classifier


def main():
    parser = argparse.ArgumentParser(description="Use a trained classifier to predict one text.")
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input text to classify, e.g. 中国银行代理的基金交易手续费是多少？"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="./models/demo_model_bow",
        help="Directory of the saved model."
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, args.model_dir.replace("./", "", 1))

    clf = Classifier()
    clf.preload(model_dir)

    result = clf.predict(args.text)
    print(result)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jieba
import joblib
from sklearn import metrics
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


class Classifier:
    def __init__(self) -> None:
        self.model: Dict[str, object] = {}
        self.model_name: Optional[str] = None

        fmt = "[%(asctime)-15s] %(levelname)s %(message)s"
        logging.basicConfig(level=logging.INFO, format=fmt)

    def fit(self, X: List[str], Y: List[str], mode: str = "SVC") -> Dict[str, object]:
        """
        训练分类器。
        当前为了尽量保持与原始代码一致，仍然使用 CountVectorizer。
        后续可以升级为 TfidfVectorizer + LinearSVC / LogisticRegression。
        """
        mode = mode.upper()
        count_clf = CountVectorizer()
        count_res = count_clf.fit_transform(X)

        if mode == "NB":
            # 为了和原脚本行为保持一致，暂时保留 GaussianNB。
            # 注意：文本计数特征更适合 MultinomialNB，后续建议替换。
            clf = GaussianNB()
            clf.fit(count_res.toarray(), Y)
        elif mode == "SVC":
            clf = SVC(probability=True, random_state=42)
            clf.fit(count_res, Y)
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'NB' or 'SVC'.")

        self.model = {
            "count_clf": count_clf,
            "model": clf,
        }
        self.model_name = mode
        return self.model

    def store(self, model_dir: str) -> None:
        logging.info("storing model to dir: %s", model_dir)
        if not self.model:
            raise RuntimeError("No model found. Call fit() before store().")

        model_path = Path(model_dir)
        model_path.mkdir(parents=True, exist_ok=True)

        model_name = self.model_name or self.model.get("model", type("Tmp", (), {})).__class__.__name__
        joblib.dump(self.model["model"], model_path / f"{model_name}_model.pkl")
        joblib.dump(self.model["count_clf"], model_path / "count_clf.pkl")

        meta = {"model_name": model_name}
        joblib.dump(meta, model_path / "meta.pkl")
        logging.info("store finished")

    def preload(self, model_dir: str) -> None:
        logging.info("loading models from dir: %s", model_dir)
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"No such dir: {model_dir}")

        try:
            self.model["count_clf"] = joblib.load(model_path / "count_clf.pkl")

            meta_file = model_path / "meta.pkl"
            if meta_file.exists():
                meta = joblib.load(meta_file)
                self.model_name = meta.get("model_name")
            else:
                # 兼容老文件命名
                self.model_name = None

            if self.model_name and (model_path / f"{self.model_name}_model.pkl").exists():
                self.model["model"] = joblib.load(model_path / f"{self.model_name}_model.pkl")
            elif (model_path / "GNB_model.pkl").exists():
                # 向后兼容原始项目中固定死的文件名
                self.model["model"] = joblib.load(model_path / "GNB_model.pkl")
            else:
                candidates = list(model_path.glob("*_model.pkl"))
                if not candidates:
                    raise FileNotFoundError("No model file found in model directory.")
                self.model["model"] = joblib.load(candidates[0])
                self.model_name = candidates[0].stem.replace("_model", "")

            logging.info("model loading success")
        except Exception as e:
            raise RuntimeError(
                "Failed to load model files. Please confirm the model directory is valid."
            ) from e

    def predict(self, text: str) -> str:
        if not self.model:
            raise RuntimeError("Call preload(model_dir) or fit(X, Y) before predict().")

        text_cut = " ".join(jieba.lcut(text.strip()))
        count_res = self.model["count_clf"].transform([text_cut])

        clf = self.model["model"]
        label = clf.predict(count_res)[0] if self.model_name != "NB" else clf.predict(count_res.toarray())[0]

        json_result = {
            "text": text_cut,
            "score": {},
            "label": label,
        }

        if hasattr(clf, "predict_proba"):
            proba_input = count_res if self.model_name != "NB" else count_res.toarray()
            probs = clf.predict_proba(proba_input)[0]
            for a_class, score in zip(clf.classes_, probs):
                json_result["score"][str(a_class)] = float(score)

        return json.dumps(json_result, ensure_ascii=False)

    def test(self, X: List[str], Y: List[str]) -> None:
        if not self.model:
            raise RuntimeError("Call preload(model_dir) or fit(X, Y) before test().")

        count_res = self.model["count_clf"].transform(X)
        clf = self.model["model"]

        predict_Y = clf.predict(count_res) if self.model_name != "NB" else clf.predict(count_res.toarray())

        print(metrics.classification_report(Y, predict_Y, digits=4))
        print("accuracy:", metrics.accuracy_score(Y, predict_Y))

    @classmethod
    def load(cls, filename: str) -> Tuple[List[str], List[str]]:
        logging.info("loading file from path: %s", filename)

        X: List[str] = []
        Y: List[str] = []

        with open(filename, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split("\t")
                if len(parts) < 2:
                    logging.warning("skip invalid line %d: %s", idx, line)
                    continue

                label = parts[0].strip()
                text = parts[1].strip()
                if not label or not text:
                    logging.warning("skip empty label/text line %d", idx)
                    continue

                Y.append(label)
                X.append(" ".join(jieba.lcut(text)))

        return X, Y


if __name__ == '__main__':
    print("This model difines the Classifier class.Please run train.py instead.")
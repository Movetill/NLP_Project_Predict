# Fund Intent Classifier

A simple NLP text classification project for classifying customer service questions into fund-related intent categories.

## Project Background

This project is based on a fund customer service scenario.  
The goal is to classify user questions into predefined categories such as:

- 购买手续费
- 撤单

Examples:

- 用信用卡买基金要手续费不？
- 怎么撤销基金申购？

## Project Structure

```text
NLP_Project/
├─ data/
│  ├─ train_data.txt
│  └─ test_data.txt
├─ models/
│  └─ demo_model_bow/
├─ outputs/
│  └─ run_info.json
├─ classifier_py3.py
├─ train.py
├─ predict.py
└─ README.md
```

## Environment

- Python 3
- jieba
- joblib
- scikit-learn

Install dependencies:

```bash
pip install jieba joblib scikit-learn
```

## Dataset Format

Each line in the dataset file should contain:

```text
label<TAB>text
```

Example:

```text
购买手续费	基金申购手续费怎么算
撤单	如何撤销网上申购基金
```

## How to Train

Run the following command:

```bash
python train.py
```

This will:

- load training data
- train the classifier
- save the model
- evaluate on the test set
- save a simple experiment record

## How to Predict

Run the following command:

```bash
python predict.py --text "中国银行代理的基金交易手续费是多少？"
```

Another example:

```bash
python predict.py --text "如何撤销网上申购基金"
```

## Current Method

The current version uses:

- `jieba` for Chinese word segmentation
- `CountVectorizer` for bag-of-words feature extraction
- `SVC` for text classification

## Example Output

```json
{
  "text": "中国银行 代理 的 基金 交易 手续费 是 多少 ？",
  "score": {
    "撤单": 0.003668080463898627,
    "购买手续费": 0.9963319195361013
  },
  "label": "购买手续费"
}
```

## Evaluation Metrics

This project uses the following evaluation metrics:

- Precision
- Recall
- F1-score
- Accuracy

## Notes

The current dataset may contain overlap between training and test samples, so the evaluation result may be overly optimistic.  
In future versions, the dataset should be cleaned and re-split to better measure generalization ability.

## Future Improvements

- Replace `CountVectorizer` with `TfidfVectorizer`
- Use `Pipeline` for cleaner modeling
- Add validation split and cross-validation
- Remove duplicated samples
- Add confusion matrix and error analysis
- Refactor the project into a cleaner GitHub-ready structure

## License

This project is for educational and experimental purposes.
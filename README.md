# LDA feature reduction + SVM: voice gender classification

A comparison of five classifiers that label voice recordings as male or female from 20 acoustic
features, after Linear Discriminant Analysis reduces those features to a single component. Course
assignment for CMP5130, Machine Learning and Pattern Recognition (Bahçeşehir University).

## Results

Test accuracy (stratified 70/30 split, `random_state=42`, 951 test samples):

| Classifier (on the LDA feature) | Accuracy |
|---|---|
| SVM, RBF kernel | **97.7%** |
| Logistic regression | 97.6% |
| SVM, linear kernel | 97.6% |
| SVM, polynomial kernel (degree 3) | 96.5% |
| Decision tree | 95.7% |

Confusion matrix for the SVM with RBF kernel:

![Confusion matrix, SVM with RBF kernel](figures/svm_rbf_kernel.png)

Confusion matrices for the other models are in [`figures/`](figures).

## Method

1. Load `voice.csv` (3,168 recordings, 20 features + label) and encode the label as 0/1.
2. Standard-scale the features (fit on the training split only).
3. Reduce with Linear Discriminant Analysis. With two classes LDA gives at most **one** component,
   so the script keeps that component and also reports the 10 original features with the largest
   LDA weights.
4. Train logistic regression, a decision tree and SVMs with linear, cubic polynomial and RBF
   kernels on the reduced feature; print accuracy and a classification report, and plot the
   confusion matrix for each.

## Run it

The data is the Kaggle *Gender Recognition by Voice* dataset, included as `voice.csv`.

```bash
pip install -r requirements.txt
python lda_svm_voice.py
```

## License

Code under the [MIT License](LICENSE). `voice.csv` is the public Gender Recognition by Voice
dataset and stays under its original terms.

# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
The model is a scikit-learn 1.5.1 `RandomForestClassifier` with 100 trees, a maximum depth of 16, at least 2 samples per leaf and `random_state=42`. It was trained in December 2026 for the Udacity project "Deploying a Machine Learning Model with FastAPI". Categorical features are one-hot encoded with a `OneHotEncoder` that ignores unknown categories, and the label is binarized with a `LabelBinarizer`. The trained model, encoder and label binarizer are saved as pickle files in `model/` (`model.pkl`, `encoder.pkl`, `lb.pkl`) and the FastAPI app in `main.py` loads them at startup.

## Intended Use
The model predicts whether a person earns more than $50K a year from census attributes such as age, education, occupation, marital status and weekly hours. It is meant for learning and for showing how to test, version and serve a model behind a REST API. It should not be used to make decisions about real people, such as hiring, lending, insurance or benefits.

## Training Data
The data is the UCI Adult (Census Income) dataset, taken from the 1994 US Census and provided as `data/census.csv`. It has 32,561 rows, 14 features and the `salary` label, and about 24% of rows are labeled `>50K`. The provided file already has the spaces after the commas removed. Missing values are stored as `?` in `workclass`, `occupation` and `native-country`, and they are kept as their own category. `train_model.py` makes a stratified 80/20 split on the label with `random_state=42`. The 26,048 training rows are used to fit the encoder, the label binarizer and the model.

## Evaluation Data
The evaluation data is the 20% hold-out set (6,513 rows) from the same split. It is transformed with the encoder and label binarizer that were fitted on the training rows only.

## Metrics
The model is scored on the `>50K` class with precision, recall and F1 (F-beta with beta = 1). On the hold-out set it reaches:

| Metric | Value |
|---|---|
| Precision | 0.7920 |
| Recall | 0.5925 |
| F1 | 0.6779 |

`slice_output.txt` reports the same three metrics for every value of every categorical feature in the hold-out set. Some examples: for `sex: Female` (2,158 rows) precision is 0.8766, recall 0.5510 and F1 0.6767, and for `sex: Male` (4,355 rows) the values are 0.7792, 0.6002 and 0.6781. Across race groups F1 goes from 0.5000 for `Amer-Indian-Eskimo` (73 rows) to 0.6829 for `White` (5,533 rows). Slices with very few rows, such as `workclass: Never-worked` with a single row, give scores of 0 or 1 that are not meaningful.

## Ethical Considerations
The features include sex, race, marital status and native country, which are sensitive attributes. The data reflects income patterns and biases from 1994, so the model can repeat historical gaps between groups. Recall is lower for women and for several smaller race groups than for the largest groups, so the model is more likely to miss high earners in those groups. The data comes from the Census Bureau and does not identify individuals, but any reuse should respect its original purpose.

## Caveats and Recommendations
The data is more than 30 years old and incomes are not adjusted for inflation, so the $50K cut-off does not mean today what it meant then. The classes are imbalanced and, at the default 0.5 threshold, the model favors precision over recall. If missing high earners is costly, lower the threshold or use class weights and then check the slice metrics again. Treat results for groups with fewer than about 100 rows as noisy. Before any use outside of teaching, retrain on current data, review fairness across the sensitive attributes and track the slice metrics after every retrain.

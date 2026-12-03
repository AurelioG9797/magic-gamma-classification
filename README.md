# MAGIC Gamma Telescope Classification

This project compares logistic regression and K-nearest neighbors (KNN) for identifying gamma-ray events in simulated telescope images. Each event has ten numerical measurements describing the image’s shape, brightness, position, and orientation.

## Dataset and methods

The [UCI MAGIC Gamma Telescope dataset](https://doi.org/10.24432/C52C8B) contains 19,020 events labeled as gamma (`g`) or hadron background (`h`).

I used a stratified 80/20 split with random seed 42, giving 15,216 training events and 3,804 test events. Both models used the same split. I standardized the features using the training data so that measurements with larger numerical scales would not dominate the KNN distance calculation. KNN classified each test event by majority vote among its five nearest training events.

## Run the project

With Python 3 installed, run these commands from the repository folder:

```bash
python3 -m pip install pandas matplotlib scikit-learn
python3 Final_Submission.py
```

Keep `magic04.data` in the same folder as the script. The file `magic04.names` describes the features and class labels.

## Results

| Classifier | Test accuracy | Correct predictions | Errors |
| --- | ---: | ---: | ---: |
| Logistic regression | 78.36% | 2,981 | 823 |
| KNN (k = 5) | 83.62% | 3,181 | 623 |

On this test set, KNN correctly classified 200 more events than logistic regression. It identified 97 more gamma events and correctly rejected 103 more background events.

## Figures

The script prints each model’s accuracy and confusion matrix, then saves two figures:

- `magic04.png` shows the two test-set confusion matrices side by side. Rows represent actual classes and columns represent predicted classes.
- `magic04_alpha.png` shows how the image orientation angle (`fAlpha`) differs between gamma and background events in the training set.


GPT-6.2 AstraMediumNoneMinimalLightMediumHighExtra HighMaxUltraPersistent

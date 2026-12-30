# 2023 Big Data Class Project for Med
Leveraging Big Data Analytics for Disease Classification Using Chatbot-Generated Features

Boston University, MET CS 777 Big Data Analytics, Fall 2023. Team project with Aditya Balasubramanian and Sahil Batham.

Medical question classification on the MedMCQA dataset using PySpark and transformers, with a chatbot on top. The models read a medical exam question and predict which answer option is correct (A, B, C or D).

## Dataset
[MedMCQA](https://huggingface.co/datasets/medmcqa) - about 183k medical entrance exam questions (train ~182.8k, validation ~4.2k, test ~6.2k) covering 21 medical subjects.

Each row has:
- `question` - the question text
- `opa`, `opb`, `opc`, `opd` - the 4 answer options
- `cop` - correct option (0 = A, 1 = B, 2 = C, 3 = D) - **this is the target**
- `exp` - explanation, `subject_name`, `topic_name`, `choice_type`

Models are evaluated on the labeled validation split.

## Project structure
| File | What it does |
|---|---|
| `pre_processing.ipynb` | Downloads MedMCQA, cleans the text (tokenize, lowercase, stop words, lemmatize, remove non alphabetic tokens), handles missing values, one hot encodes `choice_type`, saves train/test/validation CSVs |
| `RandomForest.py` | PySpark pipeline: Tokenizer -> HashingTF (5000 features) -> IDF -> Random Forest (100 trees) |
| `SVM.py` | Same TF-IDF features, Linear SVM wrapped in One-vs-Rest (Spark's LinearSVC is binary only) |
| `BERT.ipynb` | Fine tunes `bert-base-uncased` for 4 way classification of `cop` |
| `ChatBot.ipynb` | TF-IDF + Random Forest model behind a chat loop, with an LLM on Replicate writing the reply |

## How to run
```bash
pip install -r requirements.txt
```
1. Run `pre_processing.ipynb` to create `train.csv`, `validation.csv`, `test.csv`
2. `python RandomForest.py` and `python SVM.py` (put the CSVs in the same folder)
3. Run `BERT.ipynb` (a GPU is strongly recommended)
4. For the chatbot, set your Replicate token and run `ChatBot.ipynb`
   ```bash
   export REPLICATE_API_TOKEN=<your token>
   ```
   Without a token the chatbot still works, it just gives a plain answer instead of the LLM reply.

## Results (2023 class report)
Accuracy on the validation set, predicting `cop` from the question text:

| Model | Accuracy |
|---|---|
| TF-IDF + Random Forest | 57% |
| TF-IDF + SVM | 48% |
| BERT (bert-base-uncased) | 61% |

Random guessing on 4 options is 25%. BERT did best since it reads the question in context, not just word counts.

Note: the 2023 Random Forest code had the train/validation bug listed under Changes, so the 57% may be higher than a true held out score. Re-running `RandomForest.py` gives the fixed number. The 2023 SVM used scikit-learn's SVC, the version here is Spark's LinearSVC.

## Evaluation
All models are trained on the train split and evaluated on the validation split (~4.2k questions), with:
- **Accuracy** and **weighted F1**
- **Classification report** per option (precision, recall, F1 for A, B, C, D)
- **Confusion matrix**, saved as `rf_confusion_matrix.png`, `svm_confusion_matrix.png` and `bert_confusion_matrix.png`

## Changes from the original class version
- **Bug fix in `RandomForest.py`:** the validation data was accidentally assigned to `train_df`, so the model was trained and evaluated on the same rows. It now trains on train and evaluates on validation.
- **Bug fix in `BERT.ipynb`:** the learning rate scheduler was stepped after every batch instead of every epoch, which cut the learning rate by 10x every 5 batches. It now steps once per epoch.
- Added `SVM.py` for comparison with the Random Forest using the same features.
- Added evaluation to all models: accuracy, F1, classification report and confusion matrix.
- Chatbot now says what the model actually predicts (the answer option) and uses an LLM via the Replicate API for the reply.

from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, HashingTF, IDF
from pyspark.ml.classification import LinearSVC, OneVsRest
from pyspark.ml import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import matplotlib.pyplot as plt
import seaborn as sns

# Create a Spark session
spark = SparkSession.builder.appName("SVM").getOrCreate()

# Load data
train_df = spark.read.csv("train.csv", header=True, inferSchema=True)
validation_df = spark.read.csv("validation.csv", header=True, inferSchema=True)

train_df = train_df.na.drop(subset=["question"])
validation_df = validation_df.na.drop(subset=["question"])

train_df = train_df.select("question", "cop", "exp")
validation_df = validation_df.select("question", "cop", "exp")

# same TF-IDF as RF
tokenizer = Tokenizer(inputCol="question", outputCol="words")
hashing_tf = HashingTF(inputCol="words", outputCol="raw_features", numFeatures=5000)
idf = IDF(inputCol="raw_features", outputCol="features")

pipeline = Pipeline(stages=[tokenizer, hashing_tf, idf])
pipeline_model = pipeline.fit(train_df)

train_df = pipeline_model.transform(train_df)
validation_df = pipeline_model.transform(validation_df)

# LinearSVC is binary only, cop has 4 classes -> OneVsRest
svm = LinearSVC(maxIter=50, regParam=0.1)
ovr = OneVsRest(classifier=svm, labelCol="cop", featuresCol="features")
ovr = ovr.fit(train_df)

# Predict 'cop' values on the validation set
predictions = ovr.transform(validation_df)

# Evaluate the model for 'cop' on the validation set
evaluator = MulticlassClassificationEvaluator(labelCol="cop", predictionCol="prediction", metricName="accuracy")
cop_val_accuracy = evaluator.evaluate(predictions)
print(f'Accuracy for cop prediction on validation set (SVM): {cop_val_accuracy}')

f1_evaluator = MulticlassClassificationEvaluator(labelCol="cop", predictionCol="prediction", metricName="f1")
print(f'F1 for cop prediction on validation set (SVM): {f1_evaluator.evaluate(predictions)}')

# report + confusion matrix
pred_pd = predictions.select("cop", "prediction").toPandas()
print(classification_report(pred_pd["cop"], pred_pd["prediction"], zero_division=0))

cm = confusion_matrix(pred_pd["cop"], pred_pd["prediction"])
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["A", "B", "C", "D"], yticklabels=["A", "B", "C", "D"])
plt.xlabel("Predicted option")
plt.ylabel("Correct option")
plt.title("SVM - validation set")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png")

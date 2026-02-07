# smart_irrigation_simple.py
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

# 1) Spark session
spark = SparkSession.builder.getOrCreate()
spark.sparkContext.setLogLevel("WARN")

data = spark.read.csv("data/smart_irrigation.csv", header=True, inferSchema=True)

data.show(5)
data.printSchema()

numeric_cols = ["soil_moisture", "humidity", "temperature"]

cat_cols = ["crop_type", "region"]

data = data.dropna(subset=numeric_cols + ["water_requirement"])

for c in cat_cols:
    idx = StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    data = idx.fit(data).transform(data)

ohe = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat_cols],
                    outputCols=[f"{c}_vec" for c in cat_cols],
                    handleInvalid="keep")
data = ohe.fit(data).transform(data)

assembler = VectorAssembler(
    inputCols=numeric_cols + [f"{c}_vec" for c in cat_cols],
    outputCol="features"
)
data = assembler.transform(data)

# 4) Train/test split
train, test = data.randomSplit([0.8, 0.2], seed=42)

# ---------------- Linear Regression ----------------
lr = LinearRegression(featuresCol="features", labelCol="water_requirement")
lr_model = lr.fit(train)
lr_pred = lr_model.transform(test)

rmse_eval = RegressionEvaluator(labelCol="water_requirement", predictionCol="prediction", metricName="rmse")
r2_eval = RegressionEvaluator(labelCol="water_requirement", predictionCol="prediction", metricName="r2")

print("Linear Regression Results:")
print("RMSE :", rmse_eval.evaluate(lr_pred))
print("R2   :", r2_eval.evaluate(lr_pred))

# Peek at predictions
lr_pred.select("soil_moisture","humidity","temperature","crop_type","region","water_requirement","prediction") \
       .show(10, truncate=False)

# Optional: save predictions to CSV (uncomment to enable)
# lr_pred.select("soil_moisture","humidity","temperature","crop_type","region","water_requirement","prediction") \
#       .coalesce(1).write.mode("overwrite").option("header",True).csv("out/predictions_simple")

# ---------- Line Chart: Actual vs Predicted ----------
import matplotlib.pyplot as plt
import pandas as pd
import os

# Convert Spark predictions to pandas
pdf = lr_pred.select("water_requirement", "prediction").toPandas()

# Take first 10 samples for visualization
pdf = pdf.head(10)

# Plot
plt.figure(figsize=(8,4))
plt.plot(pdf.index + 1, pdf["water_requirement"], marker='o', color='blue', label='Actual (water_requirement)')
plt.plot(pdf.index + 1, pdf["prediction"], marker='o', color='red', label='Predicted (prediction)')
plt.title("Actual vs Predicted Water Requirement")
plt.xlabel("Sample Index")
plt.ylabel("Water Requirement (liters/unit)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# Save the chart
output_dir = "out"
os.makedirs(output_dir, exist_ok=True)
chart_path = os.path.join(output_dir, "water_requirement_line_chart.png")
plt.savefig(chart_path)
plt.show()

print(f" Line chart saved at: {chart_path}")

spark.stop()

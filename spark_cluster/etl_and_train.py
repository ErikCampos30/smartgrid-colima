import os
from dotenv import load_dotenv
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression

load_dotenv()
SPARK_MASTER = os.getenv("SPARK_MASTER", "spark://100.126.163.49:7077")
MASTER_IP = os.getenv("MASTER_IP", "100.126.163.49")
NUM_ROWS = int(os.getenv("NUM_ROWS", "500000"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "Z:")

spark = SparkSession.builder \
    .appName("SmartGrid_Colima_ETL_MLlib") \
    .master(SPARK_MASTER) \
    .config("spark.driver.host", MASTER_IP) \
    .config("spark.driver.bindAddress", MASTER_IP) \
    .config("spark.executor.memory", "1500m") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

zones = F.array(
    F.lit("Centro"),
    F.lit("Villa de Alvarez"),
    F.lit("Residencial Esmeralda"),
    F.lit("Lomas de Circunvalacion"),
    F.lit("Zona Industrial")
)

print(f"Generando {NUM_ROWS:,} registros IoT distribuidos en 3 nodos...")
df_iot = spark.range(0, NUM_ROWS, numPartitions=12) \
    .withColumn("meter_id", F.concat(F.lit("MTR-COL-"), F.lpad((F.col("id") % 50000).cast("string"), 5, "0"))) \
    .withColumn("zone", F.element_at(zones, (F.rand(seed=1) * 5 + 1).cast("int"))) \
    .withColumn("timestamp", F.from_unixtime(F.lit(1735689600) + (F.rand(seed=2) * 86400 * 30).cast("long"))) \
    .withColumn("voltage_v", F.round(104.0 + (F.rand(seed=3) * 32.0), 1)) \
    .withColumn("power_kw", F.round(1.2 + (F.rand(seed=4) * 18.8), 2)) \
    .withColumn("current_amp", F.round((F.col("power_kw") * 1000.0) / F.col("voltage_v"), 2)) \
    .withColumn("ambient_temp_c", F.round(22.0 + (F.rand(seed=5) * 18.0), 1)) \
    .drop("id")

parquet_path = f"{OUTPUT_DIR}/data/smartgrid_colima.parquet"
print(f"Escribiendo Lakehouse Parquet en {parquet_path}...")
df_iot.write.mode("overwrite").partitionBy("zone").parquet(parquet_path)

print("Entrenando modelo de regresion en Spark MLlib...")
df_ml = df_iot.sample(fraction=0.05, seed=42).withColumn(
    "monthly_kwh",
    F.round((F.col("power_kw") * 180.0) + ((F.col("ambient_temp_c") - 22.0) * 25.0) + (F.rand(seed=6) * 40.0), 2)
)

indexer = StringIndexer(inputCol="zone", outputCol="zone_idx", handleInvalid="keep")
encoder = OneHotEncoder(inputCol="zone_idx", outputCol="zone_vec")
assembler = VectorAssembler(inputCols=["zone_vec", "power_kw", "ambient_temp_c"], outputCol="features")
lr = LinearRegression(featuresCol="features", labelCol="monthly_kwh", maxIter=20)

model = Pipeline(stages=[indexer, encoder, assembler, lr]).fit(df_ml)
model_path = f"{OUTPUT_DIR}/models/consumption_lr_model"
model.write().overwrite().save(model_path)

print("ETL y entrenamiento MLlib finalizados correctamente.")
spark.stop()
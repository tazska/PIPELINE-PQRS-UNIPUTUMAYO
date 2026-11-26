import pandas as pd
from pymongo import MongoClient

# Connect to the local docker instance
client = MongoClient("mongodb://localhost:27017/")

# List databases to see where it was restored
print("Databases:", client.list_database_names())

# Pick your database and collection
db = client["VentanillaUnica"] # or the DB name shown above
print("Collections:", db.list_collection_names())

collection_name = db.list_collection_names()[0]
df = pd.DataFrame(list(db[collection_name].find()))

print(df.head())

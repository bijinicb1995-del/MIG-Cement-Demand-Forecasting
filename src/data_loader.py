import sqlite3
import pandas as pd
from pathlib import Path

# Define project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_cement_data():
    db_path= PROJECT_DIR/"data"/"raw"/"MIG_Cement_Records.db"  #db path
    conn = sqlite3.connect(db_path)   #connect to sqlite db

    #sql query to retrieve cement data
    query = """
    SELECT
        o.date, o.site_id, s.region, s.behavior, o.cement_type,
        o.planned_pour_tonnes, o.consumed_tonnes,
        o.opening_inventory_tonnes, o.deliveries_tonnes,
        o.closing_inventory_tonnes, o.rain_mm, o.avg_temp_c,
        o.silo_capacity
    FROM Operations o
    JOIN Sites s ON o.site_id = s.site_id
    """

    df = pd.read_sql_query(query, conn)  #load data into pandas df
    conn.close()    #close db connection

    df['date'] = pd.to_datetime(df['date'])   #convert date column to datetime
    return df


# Test data loading
if __name__ == "__main__":

    cement_df = load_cement_data()

    print("Cement data loaded successfully!")
    print("\nDataset shape:", cement_df.shape)
    print("\nFirst five rows:")
    print(cement_df.head())

    print("\nDataset information:")
    print(cement_df.info())
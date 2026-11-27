from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent.parent

import pandas as pd
from data_loader import load_cement_data

def inspect_data(df):

    print("\nDATA QUALITY REPORT")

    # Dataset information
    print("\n1. Dataset Shape:")
    print(df.shape)

    # Data types
    print("\n2. Data Types:")
    print(df.dtypes)

    # Missing values
    print("\n3. Missing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\n4. Duplicate Records:")
    print(df.duplicated().sum())

    # Statistical summary
    print("\n5. Statistical Summary:")
    print(df.describe())

    # Date range
    print("\n6. Date Range:")
    print("Start:", df['date'].min())
    print("End:", df['date'].max())


#data validation
def validate_data(df):

    print("\nDATA VALIDATION")

    # Check negative values
    numerical_columns = [
        'planned_pour_tonnes',
        'consumed_tonnes',
        'opening_inventory_tonnes',
        'deliveries_tonnes',
        'closing_inventory_tonnes',
        'rain_mm',
        'silo_capacity'
    ]

    for col in numerical_columns:
        print(f"\nNegative values in {col}:")
        print((df[col] < 0).sum())

    # Check inventory exceeding silo capacity
    print("\nInventory exceeding silo capacity:")

    print(
        (df['closing_inventory_tonnes'] >
         df['silo_capacity']).sum()
    )

    # Check consumption exceeding planned quantity
    print("\nConsumption exceeding planned quantity:")

    print(
        (df['consumed_tonnes'] >
         df['planned_pour_tonnes']).sum()
    )

#investigate inventory issue
def investigate_inventory(df):

    print("\nINVENTORY INVESTIGATION")

    # Filter records exceeding silo capacity
    abnormal = df[
        df['closing_inventory_tonnes'] >
        df['silo_capacity']
    ]

    print("\nNumber of abnormal records:")
    print(len(abnormal))

    print("\nFirst 10 abnormal records:")

    print(
        abnormal[
            [
                'date',
                'site_id',
                'region',
                'cement_type',
                'closing_inventory_tonnes',
                'silo_capacity'
            ]
        ].head(10).to_string(index=False)
    )

    print("\nExceeding inventory statistics:")

    print(
        abnormal[
            [
                'closing_inventory_tonnes',
                'silo_capacity'
            ]
        ].describe()
    )


#check inventory balance
def check_inventory_balance(df):

    print("\nINVENTORY BALANCE CHECK")

    df = df.copy()

    df['expected_closing_inventory'] = (
        df['opening_inventory_tonnes']
        + df['deliveries_tonnes']
        - df['consumed_tonnes']
    )

    df['inventory_difference'] = (
        df['closing_inventory_tonnes']
        - df['expected_closing_inventory']
    )

    print("\nInventory difference statistics:")
    print(df['inventory_difference'].describe())

    # Check significant inventory differences

    tolerance = 0.01
    significant_differences = (
        df['inventory_difference'].abs() > tolerance  + 1e-9
    )
    print("\nRecords with significant inventory differences:")
    print(significant_differences.sum()) 
    

    print("\nFirst 10 records:")
    print(
        df[
            [
                'date',
                'site_id',
                'opening_inventory_tonnes',
                'deliveries_tonnes',
                'consumed_tonnes',
                'closing_inventory_tonnes',
                'inventory_difference'
            ]
        ].head(10)
    )



if __name__ == "__main__":

    df = load_cement_data()

    inspect_data(df)

    validate_data(df)

    investigate_inventory(df)

    check_inventory_balance(df)


    # Save processed dataset
    output_path = PROJECT_DIR / "data" / "processed" / "cement_cleaned.csv"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print(f"\nCleaned dataset saved to: {output_path}")
    
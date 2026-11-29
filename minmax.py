import pandas as pd

# Load the CSV file
df = pd.read_csv('output/burnman_native_comparison.csv')

# Get min and max for all numeric columns
mins = df.min(numeric_only=True)
maxs = df.max(numeric_only=True)
avg = df.mean(numeric_only=True)

for col in mins.index:
  print(f'{col}, {mins[col]}, {maxs[col]}, {avg[col]}')

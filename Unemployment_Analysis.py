import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("unemployment.csv")

# Show first rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Basic Statistics
print("\nStatistics:")
print(df.describe())

# Convert Date Column
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Plot Unemployment Rate Over Time
plt.figure(figsize=(12,6))

plt.plot(
    df["Date"],
    df["Estimated Unemployment Rate (%)"]
)

plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Average Unemployment by Region
avg_unemployment = df.groupby("Region")[
    "Estimated Unemployment Rate (%)"
].mean()

print("\nAverage Unemployment Rate by Region:")
print(avg_unemployment.sort_values(ascending=False))
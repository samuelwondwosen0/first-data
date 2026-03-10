# ================================
# GreenLeaf Delivery Optimization
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("greenleaf_messy_delivery_data.csv")

print("Initial dataset shape:", df.shape)
print(df.head())


# -----------------------------
# 2. DATA CLEANING
# -----------------------------

# Fix date formats
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Convert time columns
df['Delivery_Time_Expected'] = pd.to_datetime(df['Delivery_Time_Expected'], format='%H:%M', errors='coerce')
df['Delivery_Time_Actual'] = pd.to_datetime(df['Delivery_Time_Actual'], format='%H:%M', errors='coerce')

# Handle missing values
df['Distance_KM'] = df['Distance_KM'].fillna(df['Distance_KM'].median())
df['Customer_Rating'] = df['Customer_Rating'].fillna(df['Customer_Rating'].mean())

# Remove impossible distances (>40 km for local delivery)
df = df[df['Distance_KM'] < 40]

print("Dataset after cleaning:", df.shape)


# -----------------------------
# 3. FEATURE ENGINEERING
# -----------------------------

# Delivery delay in minutes
df['Delivery_Delay_Min'] = (
    df['Delivery_Time_Actual'] - df['Delivery_Time_Expected']
).dt.total_seconds() / 60

# Day of week
df['Day_of_Week'] = df['Date'].dt.day_name()

# Hour of expected delivery
df['Delivery_Hour'] = df['Delivery_Time_Expected'].dt.hour

# Late delivery flag
df['Late'] = df['Delivery_Delay_Min'] > 0


# -----------------------------
# 4. ANALYSIS
# -----------------------------

# Driver performance
driver_perf = df.groupby('Driver_ID').agg({
    'Delivery_Delay_Min':'mean',
    'Customer_Rating':'mean',
    'Order_ID':'count'
}).sort_values('Delivery_Delay_Min')

print("\nDriver Performance")
print(driver_perf)


# Delay by day
delay_day = df.groupby('Day_of_Week')['Delivery_Delay_Min'].mean()

print("\nAverage Delay by Day")
print(delay_day)


# Correlation distance vs rating
corr = df['Distance_KM'].corr(df['Customer_Rating'])
print("\nCorrelation between Distance and Rating:", corr)


# -----------------------------
# 5. VISUALIZATIONS
# -----------------------------

sns.set_style("whitegrid")


# Driver leaderboard
plt.figure()
driver_perf['Delivery_Delay_Min'].plot(kind='bar')
plt.title("Average Delivery Delay by Driver")
plt.ylabel("Delay (minutes)")
plt.xlabel("Driver")
plt.show()


# Delay by day
plt.figure()
delay_day.plot(kind='bar')
plt.title("Average Delay by Day of Week")
plt.ylabel("Delay (minutes)")
plt.show()


# Distance vs rating
plt.figure()
plt.scatter(df['Distance_KM'], df['Customer_Rating'])
plt.xlabel("Distance (KM)")
plt.ylabel("Customer Rating")
plt.title("Distance vs Customer Rating")
plt.show()


# Heatmap: delays by hour and day
heatmap_data = df.pivot_table(
    values='Delivery_Delay_Min',
    index='Day_of_Week',
    columns='Delivery_Hour',
    aggfunc='mean'
)

plt.figure()
sns.heatmap(heatmap_data)
plt.title("Delivery Delay Heatmap (Day vs Hour)")
plt.show()


# -----------------------------
# 6. KPI SUMMARY
# -----------------------------

total_orders = df['Order_ID'].count()
avg_delay = df['Delivery_Delay_Min'].mean()
late_percent = df['Late'].mean()*100
avg_rating = df['Customer_Rating'].mean()

print("\n===== KPI SUMMARY =====")

print("Total Orders:", total_orders)
print("Average Delay (minutes):", round(avg_delay,2))
print("Late Deliveries (%):", round(late_percent,2))
print("Average Rating:", round(avg_rating,2))

# -----------------------------
# 7. KEY INSIGHTS
# -----------------------------

worst_day = delay_day.idxmax()

print("\n===== KEY INSIGHTS =====")

print("Worst delivery day:", worst_day)

print("Drivers with highest delays:")
print(driver_perf.sort_values('Delivery_Delay_Min', ascending=False).head(3))
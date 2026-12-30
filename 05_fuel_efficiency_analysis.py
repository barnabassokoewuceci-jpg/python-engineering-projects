import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
import numpy as np
df = pd.read_csv("plant_step1.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
print(df.shape)
limits = {"reactor_temp_k": (300, 400), "pressure_bar": (0.5, 6), "steam_flow_kg_h": (0, 3000), "fuel_flow_kg_h": (0, 400)}
for col, (low, high) in limits.items():
    bad = (df[col] < low) | (df[col] > high)
    print(col, "out of range:", bad.sum())
    df.loc[bad, col] = np.nan
    print(df.isna().sum())
cols = ["reactor_temp_k", "pressure_bar", "steam_flow_kg_h", "fuel_flow_kg_h"]
df = df.set_index("timestamp")
df[cols] = df[cols].interpolate(method="time", limit=3, limit_area="inside")
print(df[cols].isna().sum())
df = df.dropna(subset=cols)
print("rows kept:", len(df))
clean = pd.read_csv("plant_sensors_clean.csv")
clean["timestamp"] = pd.to_datetime(clean["timestamp"])
clean = clean.set_index("timestamp")
common = df.index.intersection(clean.index)
err = (df.loc[common, "reactor_temp_k"] - clean.loc[common, "reactor_temp_K"]).abs()
print("Mean abs error (K):", round(err.mean(), 3))
print("Max abs error (K):", round(err.max(), 2))
df.reset_index().to_csv("plant_cleaned.csv", index=False)
print("saved plant_cleaned.csv", len(df))
import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
df = pd.read_csv("plant_cleaned.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["date"] = df["timestamp"].dt.date
df["fuel_per_1000kg_steam"] = df["fuel_flow_kg_h"] / df["steam_flow_kg_h"] * 1000
daily = df.groupby("date")["fuel_per_1000kg_steam"].mean()
print(daily.round(1).head(5))
print("typical (median):", round(daily.median(), 1))
print(daily.sort_values(ascending=False).head(6).round(1))
import matplotlib.pyplot as plt
baseline = daily.median()
plt.figure(figsize=(10, 4))
plt.plot(daily.index, daily.values, marker="o")
plt.axhline(baseline, linestyle="--", color="grey", label=f"Typical (median) {baseline:.0f}")
plt.xlabel("Date")
plt.ylabel("Fuel per 1000 kg steam (kg)")
plt.title("Daily fuel use per 1000 kg steam (synthetic data)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("daily_fuel_efficiency.png")
print("saved daily_fuel_efficiency.png")
plt.show()
high = daily[daily > baseline * 1.08]
print("Flagged days:", [str(d) for d in high.index])
steam_by_day = df.groupby("date")["steam_flow_kg_h"].sum()
extra_fuel_kg = ((high - baseline) * steam_by_day[high.index] / 1000).sum()
price = 0.80   # $/kg, illustrative
ef = 3.15      # kg CO2 per kg fuel, illustrative
print(f"Extra fuel: {extra_fuel_kg:,.0f} kg")
print(f"Extra cost: ${extra_fuel_kg * price:,.0f}")
print(f"Extra CO2: {extra_fuel_kg * ef / 1000:,.1f} tonnes")
extra_after_first = ((high.iloc[1:] - baseline) * steam_by_day[high.index[1:]] / 1000).sum()
print(f"Extra fuel if fixed after day 1: {extra_after_first:,.0f} kg")
print(f"Saved by catching it early: {extra_fuel_kg - extra_after_first:,.0f} kg")
print(((high / baseline - 1) * 100).round(1))
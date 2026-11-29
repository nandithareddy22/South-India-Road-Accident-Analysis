# 🚦 South India Road Accident Analysis (2016–2025)

What really causes road accidents in South India? I analysed **400 accident records across 5 states and 10 years** using **SQL + Python** to find out.

🔗 **[View the full report](https://nandithareddy22.github.io/South-India-Road-Accident-Analysis/)**

## 📊 At a Glance

| 400 accidents | 157 deaths | 426 injuries | 5 states |
|:---:|:---:|:---:|:---:|

## 🔍 What the Data Says

- 🏎️ **Over-speeding** is the #1 cause (120 accidents), but **fatigue/overloading** is the deadliest, with a 46% fatal rate.
- 🛵 **Two-wheelers** are involved in 44% of all accidents.
- 🛣️ **Highways** are the most lethal roads, with fatal rates of about 37–38%.
- 🌙 **Night accidents** are more severe: 33% fatal vs 29% in the day.
- 📍 **Tamil Nadu** has the most accidents (104), while **Karnataka** has the most deaths (40).
- 🏙️ **Hyderabad, Chennai and Bengaluru** are the top accident cities.
- 📉 Fatalities peaked in **2019 (25)** and were lowest in **2025 (7)**.

## 🛠️ Tech Stack

`Python` · `Pandas` · `Matplotlib` · `SQL (SQLite)` · `Excel`

## 📁 What's Inside

- `index.html`: full analysis report
- `road-accident-analysis.py`: analysis script (cleaning, SQL queries, 12 charts)
- `data/data-set.xlsx`: raw (uncleaned) dataset
- `requirements.txt`: Python libraries needed

## ▶️ Run It

    pip install -r requirements.txt
    python road-accident-analysis.py

The script cleans the raw data, runs the SQL queries and saves 12 charts as PNG files.

## 💡 Takeaway

Targeting **highway speeding, driver fatigue and night-time visibility** could save the most lives.

> **Note:** This project uses a 400-record sample dataset (40 accidents per year), so findings illustrate the analysis method rather than official national statistics.

---
👤 **Palakurthi Sri Nanditha** · [GitHub](https://github.com/nandithareddy22)

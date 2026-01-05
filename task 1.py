#!/usr/bin/env python
# coding: utf-8

# In[3]:


# ================================
# 1. Importing Libraries & Load Data
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Loading dataset
df = pd.read_csv("hotel_bookings.csv")

# First look
print(df.shape)
print(df.info())
df.head()


#1.1 Missing Data Handling
# Check missing values
print(df.isnull().sum())

# Strategy:
# - children: replace NaN with 0 (most bookings have no children)
# - country: replace NaN with 'Unknown'
# - agent, company: replace NaN with 0 (meaning "no agent/company")

df['children'].fillna(0, inplace=True)
df['country'].fillna('Unknown', inplace=True)
df['agent'].fillna(0, inplace=True)
df['company'].fillna(0, inplace=True)

print("Verifying Again for missing ")
# Verify again
print(df.isnull().sum())


#1.2 Outlier Detection
# Checking distribution of adr
plt.figure(figsize=(8,5))
sns.boxplot(x=df['adr'])
plt.title("ADR Outlier Check")
plt.show()

# Removing extreme ADR values (some rows have adr > 5000 which are unrealistic)
df = df[df['adr'] < 5000]

# Lead time checks
plt.figure(figsize=(8,5))
sns.boxplot(x=df['lead_time'])
plt.title("Lead Time Outlier Check")
plt.show()

# Captioning very high lead_time (say > 365 days = 1 year ahead)
df['lead_time'] = np.where(df['lead_time'] > 365, 365, df['lead_time'])



#1.3 Data Type Conversion
# Convert 'reservation_status_date' to datetime
df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'], errors='coerce')

# Convert categorical columns with limited unique values to category type
categorical_cols = [
    'hotel', 'meal', 'country', 'market_segment', 'distribution_channel',
    'reserved_room_type', 'assigned_room_type', 'deposit_type',
    'customer_type', 'reservation_status'
]

for col in categorical_cols:
    df[col] = df[col].astype('category')

# Ensure agent and company are integers
df['agent'] = df['agent'].astype(int)
df['company'] = df['company'].astype(int)

print("After Total Cleaning and PreProcessing :")
print(df.info())

#Saving Cleaned Dataset
df.to_csv("hotel_bookings_cleaned.csv", index=False)
print("✅ Cleaned data saved as 'hotel_bookings_cleaned.csv'")




# In[4]:


#Feature Engineering

df_cleaned = pd.read_csv("hotel_bookings_cleaned.csv")

# Double-checking
print(df_cleaned.shape)
df_cleaned.head()


#2.1 Feature Scaling : I'm scaling numerical features such as lead_time, adr, stays_in_weekend_nights, stays_in_week_nights.
num_features = ['lead_time', 'adr', 'stays_in_weekend_nights', 'stays_in_week_nights']

scaler = StandardScaler()
df_cleaned[num_features] = scaler.fit_transform(df_cleaned[num_features])


#2.2 Categorical Grouping (Lead Time Category)
def lead_time_category(x):
    if x < 30:
        return "Short"
    elif 30 <= x < 90:
        return "Medium"
    else:
        return "Large"

# Note: Since lead_time is scaled, we should use the original value before scaling
# So reloading unscaled 'lead_time' just for grouping
df_raw = pd.read_csv("hotel_bookings_cleaned.csv")

df_cleaned['lead_time_category'] = df_raw['lead_time'].apply(lead_time_category)

print(df_cleaned['lead_time_category'].value_counts())



# In[4]:


# ================================
# 3. Complex Calculations & Advanced Functions
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Loading cleaned dataset
df = pd.read_csv("hotel_bookings_cleaned.csv")

# For charts aesthetics
sns.set(style="whitegrid", palette="muted")

#3.1 Running Total Analysis (Cumulative Cancellations Over Time)
# We are use reservation_status_date sorted by time, and take cumulative sum of cancellations.

# Converting to datetime if not already
df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'])

# Filtering only cancellations
canceled = df[df['is_canceled'] == 1]

# Grouping by date and count cancellations
cancel_daily = canceled.groupby('reservation_status_date').size().reset_index(name='cancellations')

# Running total (cumulative cancellations)
cancel_daily['running_total'] = cancel_daily['cancellations'].cumsum()

plt.figure(figsize=(6,3))
plt.plot(cancel_daily['reservation_status_date'], cancel_daily['running_total'], color='red')
plt.title("Running Total of Cancellations Over Time", fontsize=10)
plt.xlabel("Date")
plt.ylabel("Cumulative Cancellations")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



#3.2 Weighted Booking Score
#Weighted score considers both past cancellations and successful bookings, giving balance.

# Avoiding divide by zero
df['weighted_booking_score'] = df['previous_cancellations'] / (df['previous_bookings_not_canceled'] + 1)

# Distribution plot 
plt.figure(figsize=(5,3))
sns.histplot(df['weighted_booking_score'], bins=50, kde=True, color="blue")
plt.title("Weighted Booking Score Distribution", fontsize=10)
plt.xlabel("Weighted Cancellation Rate")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


#3.3 Dynamic Rank Calculation (Hotels by Cancellation Rate)
#Computing cancellation rate = canceled / total per hotel, then rank.
hotel_cancel_rate = df.groupby('hotel')['is_canceled'].mean().reset_index()
hotel_cancel_rate['rank'] = hotel_cancel_rate['is_canceled'].rank(ascending=False)

# Bar chart with rank
plt.figure(figsize=(5,3))
sns.barplot(x='hotel', y='is_canceled', data=hotel_cancel_rate, hue='hotel', dodge=False)
plt.title("Hotel Cancellation Rate Ranking", fontsize=10)
plt.ylabel("Cancellation Rate")
plt.tight_layout()
plt.show()

hotel_cancel_rate.sort_values("rank")



# In[7]:


# ================================
# 4. Advanced Filtering & Parameterized Visualizations
# ================================

#4.1 Dynamic Market Segment Analysis

import ipywidgets as widgets
from IPython.display import display

# Dropdown with all market segments
segment_dropdown = widgets.Dropdown(
    options=df['market_segment'].unique(),
    description='Segment:',
    disabled=False,
)

def market_segment_analysis(segment):
    seg_df = df[df['market_segment'] == segment]
    cancel_rate = seg_df['is_canceled'].mean()
    print(f"Market Segment: {segment} | Cancellation Rate: {cancel_rate:.2%}")

    plt.figure(figsize=(5,3))
    sns.countplot(x="is_canceled", data=seg_df, palette="Set2")
    plt.title(f"Cancellations in {segment}", fontsize=10)
    plt.xticks([0,1], ["Not Canceled","Canceled"])
    plt.tight_layout()
    plt.show()

# Displaying widget + bind function
widgets.interactive(market_segment_analysis, segment=segment_dropdown)





# In[9]:


#4.2 Find High-Risk Customers (Dynamic Filtering)

import ipywidgets as widgets
from IPython.display import display

# Slider to pick cancellation threshold
threshold_slider = widgets.IntSlider(
    value=2, min=1, max=60, step=1,
    description="Cancel Threshold:",
    continuous_update=False
)

def high_risk_customers(threshold):
    # Filter dynamically based on user-selected threshold
    high_risk = df[df['previous_cancellations'] > threshold]
    
    if high_risk.empty:
        print(f"No customers found with > {threshold} cancellations.")
        return
    
    # Showing top 10 results
    display(high_risk[['agent','company','previous_cancellations']].drop_duplicates().head(10))
    
    # Visualization: count of high-risk by agent
    top_agents = high_risk['agent'].value_counts().head(10)
    
    plt.figure(figsize=(5,3))
    sns.barplot(x=top_agents.index, y=top_agents.values, palette="Reds_r")
    plt.title(f"High-Risk Customers (> {threshold} cancellations)", fontsize=10)
    plt.xlabel("Agent ID")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

widgets.interactive(high_risk_customers, threshold=threshold_slider)


# In[10]:


#4.3 Most Frequent Guests (Dynamic Filtering)

import ipywidgets as widgets
from IPython.display import display

# Slider for number of top guests
top_n_slider = widgets.IntSlider(
    value=10, min=5, max=30, step=1,
    description="Top N Guests:",
    continuous_update=False
)

def most_frequent_guests(top_n):
    repeat_guests = df[df['is_repeated_guest'] == 1]
    
    if repeat_guests.empty:
        print("No repeated guests found.")
        return
    
    # Top N agents as proxy for guests
    top_repeat = repeat_guests['agent'].value_counts().head(top_n)
    
    print(f"Showing Top {top_n} Frequent Guests (by Agent ID):")
    display(top_repeat)
    
    # Visualization
    plt.figure(figsize=(6,3))
    sns.barplot(x=top_repeat.index.astype(str), y=top_repeat.values, palette="Blues_r")
    plt.title(f"Top {top_n} Frequent Guests", fontsize=10)
    plt.xlabel("Agent ID")
    plt.ylabel("Number of Repeated Bookings")
    plt.tight_layout()
    plt.show()

widgets.interactive(most_frequent_guests, top_n=top_n_slider)


# In[11]:


#4.4 Seasonal Booking Trends (Dynamic Filtering)

# Dropdown for hotel type selection
hotel_dropdown = widgets.Dropdown(
    options=df['hotel'].unique(),
    description="Hotel Type:",
    disabled=False,
)

def seasonal_booking_trends(hotel_type):
    # Filtering for selected hotel
    hotel_df = df[df['hotel'] == hotel_type]
    
    # Grouping by month
    monthly_trends = hotel_df.groupby('arrival_date_month').size().reset_index(name="bookings")
    
    # To keep months in order (Jan–Dec)
    months_order = ['January','February','March','April','May','June','July',
                    'August','September','October','November','December']
    monthly_trends['arrival_date_month'] = pd.Categorical(
        monthly_trends['arrival_date_month'], categories=months_order, ordered=True
    )
    monthly_trends = monthly_trends.sort_values('arrival_date_month')
    
    # Printing summary
    print(f"Seasonal Booking Trends for {hotel_type}:")
    display(monthly_trends)
    
    plt.figure(figsize=(6,3))
    sns.barplot(x="arrival_date_month", y="bookings", data=monthly_trends, palette="viridis")
    plt.title(f"Peak Booking Months - {hotel_type}", fontsize=10)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

widgets.interactive(seasonal_booking_trends, hotel_type=hotel_dropdown)


# In[13]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Loading cleaned dataset
df = pd.read_csv("hotel_bookings_cleaned.csv")

# For charts aesthetics
sns.set(style="whitegrid", palette="muted")

#5.1 Hotel-Specific Cancellation Rate

hotel_cancel_summary = df.groupby('hotel')['is_canceled'].mean().reset_index()
hotel_cancel_summary.rename(columns={'is_canceled':'cancellation_rate'}, inplace=True)

print("Hotel-Specific Cancellation Rates:")
display(hotel_cancel_summary)

plt.figure(figsize=(5,3))
sns.barplot(x="hotel", y="cancellation_rate", data=hotel_cancel_summary, palette="coolwarm")
plt.title("Cancellation Rate by Hotel Type", fontsize=10)
plt.ylabel("Cancellation Rate")
plt.tight_layout()
plt.show()

#5.2 Countries With High Cancellation Rates
#Group by country, compute cancellation rate, sort.
country_cancel = df.groupby('country')['is_canceled'].mean().reset_index()
country_cancel.rename(columns={'is_canceled':'cancellation_rate'}, inplace=True)
country_cancel = country_cancel.sort_values('cancellation_rate', ascending=False)

print("Top 10 Countries by Cancellation Rate:")
display(country_cancel.head(10))

plt.figure(figsize=(6,3))
sns.barplot(x="country", y="cancellation_rate", data=country_cancel.head(10), palette="magma")
plt.title("Top 10 Countries - High Cancellation Rates", fontsize=10)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()




# In[5]:


# ============================================================
# 6. MODEL BUILDING (Optimized)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib 

# ==========================
# Loading dataset
# ==========================
df = pd.read_csv("hotel_bookings_cleaned.csv")

X = df.drop("is_canceled", axis=1)
y = df["is_canceled"]

# ==========================
# Identifying categorical and numerical columns
# ==========================
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

# ==========================
# Preprocessor
# Scale numeric + one-hot encode categorical
# Use sparse_output=False to remove FutureWarning
# ==========================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ]
)

# ============================================================
# 6.1 Splitting the Dataset
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# 6.2 Defining models
# ============================================================
models = {
    "LogReg": LogisticRegression(max_iter=500, solver="liblinear"),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42, n_jobs=-1),
    "GBM": GradientBoostingClassifier(random_state=42),
}

# ============================================================
# 6.3 Hyperparameter grids
# ============================================================
param_grids = {
    "LogReg": {"model__C": [0.1, 1, 10]},
    "DecisionTree": {"model__max_depth": [5, 10, 20, None]},
    "RandomForest": {"model__n_estimators": [100, 200],
                     "model__max_depth": [10, 20, None]},
    "GBM": {"model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1]}
}

# ============================================================
# Hyperparameter Tuning 
# ============================================================
best_models = {}
for name, model in models.items():
    print(f"Tuning {name}...")
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
    
    grid = RandomizedSearchCV(
        pipe,
        param_distributions=param_grids[name],
        n_iter=2,          # fewer iterations for faster tuning
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
        random_state=42
    )
    
    # Use 30% sample for faster tuning
    sample_frac = 0.3
    X_train_sample = X_train.sample(frac=sample_frac, random_state=42)
    y_train_sample = y_train.loc[X_train_sample.index]
    
    grid.fit(X_train_sample, y_train_sample)
    best_models[name] = grid.best_estimator_
    
    # Optional: save each tuned model
    joblib.dump(grid.best_estimator_, f"{name}_best_model.pkl")

# ============================================================
# 7.1 Evaluation
# ============================================================
results = {}
for name, model in best_models.items():
    print(f"Evaluating {name}...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba)
    }

# ============================================================
# 7.2 Cross-validation
# ============================================================
for name, model in best_models.items():
    print(f"Cross-validating {name}...")
    X_cv_sample = X_train.sample(frac=0.5, random_state=42)
    y_cv_sample = y_train.loc[X_cv_sample.index]
    cv_scores = cross_val_score(model, X_cv_sample, y_cv_sample, cv=3, scoring="roc_auc", n_jobs=-1)
    results[name]["CV AUC Mean"] = np.mean(cv_scores)

# ============================================================
# 7.3 Comparing model performance
# ============================================================
results_df = pd.DataFrame(results).T
print("\nModel Comparison:")
print(results_df)


# In[ ]:





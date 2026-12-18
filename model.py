"""
Customer Churn, Start to Finish: A Data Science Capstone

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - audit_table
# ---- provided: the raw export (do not edit)
import numpy as np
import pandas as pd


def load_raw_customers(n=2000, seed=7):
    """A subscription company's customer export on 2025-01-01, as messy as real ones are."""
    rs = np.random.RandomState(seed)
    tenure = rs.randint(1, 61, size=n)
    signup = pd.Timestamp("2025-01-01") - pd.to_timedelta(tenure * 30 + rs.randint(0, 30, size=n), unit="D")
    plan = rs.choice(["basic", "standard", "premium"], size=n, p=[0.5, 0.3, 0.2])
    contract = rs.choice(["monthly", "annual"], size=n, p=[0.65, 0.35])
    base = np.where(plan == "basic", 20.0, np.where(plan == "standard", 45.0, 80.0))
    charge = np.round(base + rs.normal(0, 4, size=n), 2)
    age = rs.randint(18, 75, size=n).astype(float)
    tickets = rs.poisson(1.2, size=n).astype(int)
    logins = rs.poisson(12, size=n).astype(float)
    payment = rs.choice(["card", "bank", "paypal"], size=n, p=[0.6, 0.25, 0.15])
    score = (-0.9 + 1.5 * (contract == "monthly") - 0.04 * tenure + 0.55 * tickets
             - 0.12 * logins + 0.5 * (plan == "basic"))
    churned = rs.rand(n) < 1.0 / (1.0 + np.exp(-score))
    survey = np.where(churned & (rs.rand(n) < 0.8), rs.randint(1, 6, size=n), np.nan)

    def messy(values, share):
        styles = [str.upper, str.title, lambda s: s + " ", lambda s: " " + s]
        pick = rs.randint(0, len(styles), size=n)
        change = rs.rand(n) < share
        return [styles[pick[i]](v) if change[i] else v for i, v in enumerate(values)]

    charge_text = [("$%.2f" % c) if dollar else str(c) for c, dollar in zip(charge, rs.rand(n) < 0.7)]
    df = pd.DataFrame({
        "customer_id": np.arange(10001, 10001 + n),
        "signup_date": signup.strftime("%Y-%m-%d"),
        "plan": messy(plan, 0.25),
        "contract": messy(contract, 0.2),
        "monthly_charge": charge_text,
        "age": age,
        "support_tickets": tickets,
        "logins_last_30d": logins,
        "payment_method": payment,
        "cancel_survey_score": survey,
        "churned": np.where(churned, "Yes", "No"),
    })
    df.loc[rs.rand(n) < 0.03, "monthly_charge"] = None
    df.loc[rs.rand(n) < 0.02, "plan"] = None
    df.loc[rs.rand(n) < 0.04, "age"] = np.nan
    df.loc[rs.rand(n) < 0.01, "age"] = rs.choice([0.0, 199.0])
    df.loc[rs.rand(n) < 0.05, "logins_last_30d"] = np.nan
    df.loc[rs.rand(n) < 0.01, "support_tickets"] = -1
    df = pd.concat([df, df.iloc[rs.choice(n, size=40, replace=False)]], ignore_index=True)
    return df.iloc[rs.permutation(len(df))].reset_index(drop=True)
# ---- end provided


def audit_table(df):
    return{
        "rows":int(df.shape[0]),
        "columns":int(df.shape[1]),
        "duplicate_rows":int(df.duplicated().sum()),
        "missing":{col:int(count) for col, count in df.isna().sum().items() if count>0},
        "non_numeric":[
            col for col in df.columns
            if not pd.api.types.is_numeric_dtype(df[col])
        ],
    }

# Step 2 - fix_types
import pandas as pd


def fix_types(df):
    dp=df.drop_duplicates().reset_index(drop=True).copy()
    for col in ['plan','contract','payment_method']:
        dp[col]=dp[col].str.strip().str.lower()
    dp["monthly_charge"]=(dp["monthly_charge"].str.replace("$","",regex=False).str.strip().astype(float))
    dp["signup_date"] = pd.to_datetime(dp["signup_date"])
    dp["churned"] = dp["churned"].map({"Yes": 1, "No": 0}).astype(int)
    return dp

# Step 3 - mark_invalid
def mark_invalid(df):
    df1=df.copy()
    df1.loc[(df1['age']<18)|(df1['age']>100),'age']=np.nan
    df1.loc[df1['support_tickets'] < 0, 'support_tickets'] = np.nan
    return df1

# Step 4 - churn_rate_by
def churn_rate_by(df, column):
    valid_df = df.dropna(subset=[column])
    grouped = valid_df.groupby(column)["churned"].agg(["count", "mean"])
    result = grouped.reset_index()
    result = result.rename(columns={"count": "customers", "mean": "churn_rate"})
    result = result.sort_values(by=["churn_rate", column], ascending=[False, True])
    result = result.reset_index(drop=True)

    return result

# Step 5 - find_leaky_columns
def find_leaky_columns(df, target="churned", min_present=20):
    leaky = []
    
    for col in df.columns:
        if col == target:
            continue
        
        present = df[col].notna()
        has_missing = not present.all()
        enough_present = present.sum() >= min_present
        if has_missing and enough_present:
            if df.loc[present, target].nunique() == 1:
                leaky.append(col)
                
    return leaky

# Step 6 - add_features
import pandas as pd


def add_features(df, drop_columns, snapshot="2025-01-01"):
    df1=df.copy()
    snpsht_dt=pd.to_datetime(snapshot)
    signup_dt=pd.to_datetime(df1["signup_date"])
    df1["tenure_months"]=(snpsht_dt-signup_dt).dt.days//30
    tenr_months=df1["tenure_months"].replace(0,1)
    df1["tickets_per_month"]=df1["support_tickets"]/tenr_months
    df1=df1.drop(columns=list(drop_columns),errors="ignore")
    return df1

# Step 7 - split_customers
from sklearn.model_selection import train_test_split


def split_customers(df, test_size=0.25, seed=0):
  train,test=train_test_split(df,test_size=test_size,random_state=seed,stratify=df["churned"],)
  return train.reset_index(drop=True),test.reset_index(drop=True)

# Step 8 - fit_preprocessor
def fit_preprocessor(train, numeric, categorical):
    median = {}
    mean = {}
    std = {}
    levels = {}

    for col in numeric:
        med = float(train[col].median(skipna=True))
        filled = train[col].fillna(med)
        mu = float(filled.mean())
        sigma = float(filled.std(ddof=0))
        if sigma == 0.0:
            sigma = 1.0

        median[col] = med
        mean[col] = mu
        std[col] = sigma

    for col in categorical:
        levels[col] = sorted(train[col].dropna().unique().tolist())

    return {
        "numeric": list(numeric),
        "categorical": list(categorical),
        "median": median,
        "mean": mean,
        "std": std,
        "levels": levels,
    }

# Step 9 - apply_preprocessor
import numpy as np


def apply_preprocessor(prep, df):
    cols = []
    names = []

    for col in prep["numeric"]:
        values = df[col].fillna(prep["median"][col]).to_numpy(dtype=float)
        standardized = (values - prep["mean"][col]) / prep["std"][col]
        cols.append(standardized)
        names.append(col)

    for col in prep["categorical"]:
        series = df[col]
        for level in prep["levels"][col]:
            encoded = (series == level).to_numpy(dtype=float)
            cols.append(encoded)
            names.append(f"{col}={level}")

    X = np.column_stack(cols) if cols else np.empty((len(df), 0), dtype=float)
    return X, names

# Step 10 - baseline_metrics
import numpy as np


def baseline_metrics(y_train, y_test):
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    base_rate = float(np.mean(y_train == 1))
    majority_class = 1 if base_rate > 0.5 else 0

    accuracy = float(np.mean(y_test == majority_class))

    actual_churners = (y_test == 1).sum()
    if actual_churners == 0:
        recall = 0.0
    else:
        recall = float(np.sum((y_test == 1) & (majority_class == 1)) / actual_churners)

    return {
        "majority_class": majority_class,
        "accuracy": accuracy,
        "recall": recall,
        "base_rate": base_rate,
    }

# Step 11 - train_model
from sklearn.linear_model import LogisticRegression


def train_model(X, y, C=1.0):
    model = LogisticRegression(C=C, max_iter=2000, tol=1e-8)
    model.fit(X, y)
    return model

# Step 12 - evaluate_model
import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate_model(y_true, p, threshold=0.5):
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    y_pred = (p >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    auc = float(roc_auc_score(y_true, p))

    return {
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

# Step 13 - choose_threshold
import numpy as np


def choose_threshold(y_true, p, cost_fp, cost_fn):
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)

    best_threshold = None
    best_cost = None

    for t in [round(0.05 * i, 2) for i in range(1, 20)]:
        y_pred = (p >= t).astype(int)
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        cost = fp * cost_fp + fn * cost_fn

        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_threshold = t

    return (best_threshold, best_cost)

# Step 14 - targeting_report
import numpy as np


def targeting_report(y_true, p, top_frac=0.2):
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    n = len(y_true)

    contacted = max(1, int(np.ceil(top_frac * n)))

    # Sort descending by p; kind="stable" keeps earlier index first on ties
    order = np.argsort(-p, kind="stable")
    top_idx = order[:contacted]

    churners_reached = int(np.sum(y_true[top_idx] == 1))
    total_churners = int(np.sum(y_true == 1))

    precision = float(churners_reached / contacted)
    if total_churners == 0:
        recall = 0.0
        lift = 0.0
    else:
        recall = float(churners_reached / total_churners)
        base_rate = total_churners / n
        lift = float(precision / base_rate)

    return {
        "contacted": contacted,
        "churners_reached": churners_reached,
        "recall": recall,
        "precision": precision,
        "lift": lift,
    }

# Step 15 - top_drivers
def top_drivers(model, names, k=5):
    pairs = list(zip(names, model.coef_[0]))
    
    # Sort by largest |coef| first; ties broken by name (A to Z)
    pairs.sort(key=lambda item: (-abs(item[1]), item[0]))
    
    result = []
    for name, coef in pairs[:k]:
        c = float(coef)
        direction = "raises" if c > 0 else "lowers"
        result.append((name, round(c, 3), direction))
        
    return result


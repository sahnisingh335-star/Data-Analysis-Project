# ml_model.py (updated to auto-detect cuisine column)
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

CSV_NAME = "Zomato data.csv"
TOP_K_CUISINES = 10
RANDOM_STATE = 42

def clean_rate(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    if s.upper() == 'NEW' or s == '-' or s == '': return np.nan
    m = re.search(r'(\d+(\.\d+)?)', s)
    return float(m.group(1)) if m else np.nan

def clean_cost(x):
    if pd.isna(x): return np.nan
    s = str(x).replace(',', '').strip()
    s = re.sub(r'[^\d.]','', s)
    if s == '': return np.nan
    try:
        return float(s)
    except:
        return np.nan

if not os.path.exists(CSV_NAME):
    raise FileNotFoundError(f"Can't find '{CSV_NAME}' in current folder: {os.getcwd()}")

df = pd.read_csv(CSV_NAME, low_memory=False)
print("Loaded CSV. First columns:", list(df.columns)[:10])

# --- auto-detect useful columns ---
def find_col(key_words):
    for c in df.columns:
        for kw in key_words:
            if kw.lower() in c.lower():
                return c
    return None

rate_col = find_col(['rate','rating']) or find_col(['rate']) or None
cost_col = find_col(['cost','approx']) or None
votes_col = find_col(['vote','votes','voting']) or None
online_col = find_col(['online','online_order']) or None
book_col = find_col(['book','book_table']) or None

# cuisine-like column: try multiple possibilities, else use last column
cuisine_col = find_col(['cuisine','cuisines','listed','type','categories','category'])
if cuisine_col is None:
    cuisine_col = df.columns[-1]  # fallback: last column
    print(f"No cuisine-like header found; using last column as cuisine -> '{cuisine_col}'")
else:
    print(f"Detected cuisine column -> '{cuisine_col}'")

print("Using columns mapping (detected):")
print(" rate_col:", rate_col)
print(" cost_col:", cost_col)
print(" votes_col:", votes_col)
print(" online_col:", online_col)
print(" book_col:", book_col)
print(" cuisine_col:", cuisine_col)

# safe access: if detected None, set default names (will create NaNs)
if rate_col not in df.columns:
    # try common name 'rate'
    rate_col = 'rate' if 'rate' in df.columns else None
if cost_col not in df.columns:
    # try approx cost name
    cost_col = next((c for c in df.columns if 'cost' in c.lower()), None)
if votes_col not in df.columns:
    votes_col = next((c for c in df.columns if 'vote' in c.lower()), None)
if online_col not in df.columns:
    online_col = next((c for c in df.columns if 'online' in c.lower()), None)
if book_col not in df.columns:
    book_col = next((c for c in df.columns if 'book' in c.lower()), None)

# --- create numeric columns with fallbacks ---
df['rate_num'] = df[rate_col].apply(clean_rate) if (rate_col and rate_col in df.columns) else np.nan
df['cost_num'] = df[cost_col].apply(clean_cost) if (cost_col and cost_col in df.columns) else np.nan
df['votes_num'] = pd.to_numeric(df[votes_col], errors='coerce') if (votes_col and votes_col in df.columns) else np.nan

# online/book to binary
if online_col and online_col in df.columns:
    df['online_num'] = df[online_col].astype(str).apply(lambda x: 1 if str(x).strip().lower() in ['yes','y','true','1'] else 0)
else:
    df['online_num'] = 0

if book_col and book_col in df.columns:
    df['book_num'] = df[book_col].astype(str).apply(lambda x: 1 if str(x).strip().lower() in ['yes','y','true','1'] else 0)
else:
    df['book_num'] = 0

# cuisine: take first listed item from detected column
df['cul_first'] = df[cuisine_col].fillna('Other').astype(str).apply(lambda x: x.split(',')[0].strip())

# Prepare model dataframe
df_model = df[['rate_num','cost_num','votes_num','online_num','book_num','cul_first']].copy()
before = len(df_model)
df_model = df_model.dropna(subset=['rate_num','cost_num','votes_num'])
after = len(df_model)
print(f"Rows before dropna: {before}, after dropna: {after}")

if after < 30:
    print("Warning: Very few rows after dropna. Consider checking CSV or lowering strictness.")

# fillna for online/book
df_model['online_num'] = df_model['online_num'].fillna(0)
df_model['book_num'] = df_model['book_num'].fillna(0)

# top-k cuisines
top_k = TOP_K_CUISINES
top_cuisines = df_model['cul_first'].value_counts().nlargest(top_k).index.tolist()
print("Top cuisines chosen:", top_cuisines)
df_model['cul_first'] = df_model['cul_first'].apply(lambda x: x if x in top_cuisines else 'Other')

# one-hot encode cuisines
df_final = pd.get_dummies(df_model, columns=['cul_first'], prefix='cul_first', drop_first=False)

# features & target
target = 'rate_num'
features = [c for c in df_final.columns if c != target]
X = df_final[features].fillna(0)
y = df_final[target]

print("Feature columns sample:", features[:20])

# train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

print("Training RandomForestRegressor ...")
model = RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1)
model.fit(X_train, y_train)

# evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Test MSE: {mse:.4f}")
print(f"Test R2: {r2:.4f}")

# save model + metadata (features & top cuisines)
save_dict = {
    'model': model,
    'features': features,
    'top_cuisines': top_cuisines,
    'cuisine_col': cuisine_col
}
joblib.dump(save_dict, "model_joblib.pkl")
print("Saved model to 'model_joblib.pkl' (contains model + features + top_cuisines).")
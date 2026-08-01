
import pickle, json, numpy as np, pandas as pd

bundle     = pickle.load(open("models/technical_roles_model_improved.pkl", "rb"))
clf        = bundle["model"]
roles      = bundle["roles"]
cols       = bundle["feature_cols"]
thresholds = bundle["thresholds"]

print("Model type:", type(clf).__name__)
print("Thresholds:", thresholds)
print()

fe_idx = roles.index("Frontend")
fe_clf = clf.estimators_[fe_idx]
print("Frontend sub-classifier:", type(fe_clf).__name__)
if hasattr(fe_clf, 'n_estimators'):
    print("  n_estimators:", fe_clf.n_estimators)
print()

# Load both feature vectors
gh  = json.load(open("output_features/youssefAlaaThabet_features.json"))   # adjust path if needed

print(f"Features in saved JSON: {len(gh)}")
print(f"Model feature cols: {len(cols)}")
print()

# Build the two vectors: github-only and with-cv
# We'll simulate by loading the two saved JSONs if they exist
import os
files = os.listdir("output_features/") if os.path.exists("output_features/") else []
print("Available feature JSONs:", files)

# Build a DataFrame for both and get probability
def load_vec(path):
    data = json.load(open(path))
    row = {k: (1.0 if v is True else (0.0 if v is False else float(v))) for k,v in data.items()}
    df = pd.DataFrame([row], columns=cols).fillna(0)
    return df.apply(pd.to_numeric, errors='coerce').fillna(0)

for fname in files:
    path = f"output_features/{fname}"
    try:
        X = load_vec(path).values
        probs_raw = clf.predict_proba(X)
        if isinstance(probs_raw, list):
            probs = {r: round(float(probs_raw[i][0][1]), 4) for i, r in enumerate(roles)}
        else:
            probs = {r: round(float(probs_raw[0][i]), 4) for i, r in enumerate(roles)}
        predicted = [r for r,p in probs.items() if p >= thresholds[r]]
        print(f"\n{fname}:")
        for r,p in probs.items():
            flag = " ◀" if r in predicted else ""
            print(f"  {r:<16} {p:.1%}{flag}")
    except Exception as e:
        print(f"  Error loading {fname}: {e}")


print()
print("="*60)
print("MARGINAL EFFECT: which CV features hurt Frontend probability?")
print("(difference when each new feature is zeroed vs kept)")
print("="*60)
# Load both JSONs
import sys
if len(files) >= 2:
    # find the with-cv and without-cv files
    with_cv    = [f for f in files if 'withcv' in f.lower() or 'with_cv' in f.lower()]
    without_cv = [f for f in files if 'withoutcv' in f.lower() or 'without_cv' in f.lower() or (f not in (with_cv or []))]
    print("With CV files:", with_cv)
    print("Without CV files:", without_cv)
    
    if with_cv and without_cv:
        X_with    = load_vec(f"output_features/{with_cv[0]}")
        X_without = load_vec(f"output_features/{without_cv[0]}")
        
        def fe_prob(X):
            pr = clf.predict_proba(X)
            if isinstance(pr, list):
                return float(pr[fe_idx][0][1])
            return float(pr[0][fe_idx])
        
        base_prob = fe_prob(X_with)
        print(f"\nBaseline Frontend prob (with CV): {base_prob:.4f}")
        
        # Find columns that differ between with/without
        diff_cols = [c for c in cols if abs(float(X_with[c].iloc[0]) - float(X_without[c].iloc[0])) > 1e-6]
        print(f"Columns that differ: {len(diff_cols)}")
        
        effects = []
        for col in diff_cols:
            X_test = X_with.copy()
            X_test[col] = X_without[col].iloc[0]  # revert this one feature to GitHub-only value
            p = fe_prob(X_test)
            effect = p - base_prob  # positive = removing this feature INCREASES prob = it was hurting
            effects.append((col, float(X_without[col].iloc[0]), float(X_with[col].iloc[0]), effect))
        
        effects.sort(key=lambda x: x[3], reverse=True)
        print("\nFeatures that HURT Frontend when added by CV (reverting them increases prob):")
        for col, v_gh, v_cv, eff in effects:
            if eff > 0.001:
                print(f"  {col:<45} gh={v_gh:.4f} cv={v_cv:.4f}  hurt={eff:+.4f}")
        
        print("\nFeatures that HELP Frontend when added by CV:")
        for col, v_gh, v_cv, eff in effects:
            if eff < -0.001:
                print(f"  {col:<45} gh={v_gh:.4f} cv={v_cv:.4f}  help={eff:+.4f}")
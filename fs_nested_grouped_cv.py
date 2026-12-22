# =======================
# Nested, mouse-grouped comparison of ANOVA / RF-RFECV / GBT feature selection.
# =======================
import sys, json, time, itertools
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import f1_score, accuracy_score
from sklearn.inspection import permutation_importance

path, out, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_excel(path)
F = [c for c in df.columns if c.endswith("_N")]
assert len(F) == 77
X = df[F].values                            
y = df["class"].values
groups = df["MouseID"].astype(str).str.split("_").str[0].values   # mouse ID
assert (pd.Series(y).groupby(groups).nunique() == 1).all()

K_GRID = [5, 10, 15, 20, 30, 40]
RF_GRID = {"max_features": ["sqrt", "log2"], "max_depth": [None, 10]}
GBT_GRID = {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}

def rf(**kw):
    return RandomForestClassifier(n_estimators=150, random_state=0, n_jobs=-1, **kw)

def pre():
    return [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]

def inner(seed):
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)

def scores(yt, yp, gt):
    mv = pd.DataFrame({"g": gt, "t": yt, "p": yp}).groupby("g").agg(
        t=("t", "first"), p=("p", lambda s: s.value_counts().index[0]))
    return dict(f1w=f1_score(yt, yp, average="weighted"),
                f1m=f1_score(yt, yp, average="macro"),
                acc=accuracy_score(yt, yp),
                mouse_acc=accuracy_score(mv.t, mv.p))

def fit_topk(Xtr, ytr, gtr, ranking, seed):
    """choose k for a fixed ranking with the downstream RF, inner CV"""
    best = None
    for k in K_GRID:
        cols = ranking[:k]
        gs = GridSearchCV(rf(), {"max_features": RF_GRID["max_features"], "max_depth": RF_GRID["max_depth"]},
                          scoring="f1_weighted", cv=inner(seed), n_jobs=1)
        gs.fit(Xtr[:, cols], ytr, groups=gtr)
        if best is None or gs.best_score_ > best[0]:
            best = (gs.best_score_, k, gs.best_estimator_)
    return best

rows, sel = [], {m: [] for m in ["ANOVA", "RF-RFECV", "GBT"]}
perm = []
t0 = time.time()
for r in range(R):
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + r)
    for f, (tr, te) in enumerate(outer.split(X, y, groups)):
        seed = 1000 * r + f
        P = Pipeline(pre()).fit(X[tr])
        Xtr, Xte = P.transform(X[tr]), P.transform(X[te])
        ytr, yte, gtr, gte = y[tr], y[te], groups[tr], groups[te]

        # baseline: all proteins
        gs = GridSearchCV(rf(), RF_GRID, scoring="f1_weighted", cv=inner(seed)).fit(Xtr, ytr, groups=gtr)
        rows.append(dict(rep=r, fold=f, method="All proteins", k=77, **scores(yte, gs.predict(Xte), gte)))

        # filter: ANOVA 
        pipe = Pipeline([("sel", SelectKBest(f_classif)), ("clf", rf())])
        gs = GridSearchCV(pipe, {"sel__k": K_GRID, **{"clf__" + a: v for a, v in RF_GRID.items()}},
                          scoring="f1_weighted", cv=inner(seed)).fit(Xtr, ytr, groups=gtr)
        chosen = np.where(gs.best_estimator_.named_steps["sel"].get_support())[0]
        sel["ANOVA"].append([F[i] for i in chosen])
        rows.append(dict(rep=r, fold=f, method="ANOVA", k=len(chosen), **scores(yte, gs.predict(Xte), gte)))

        # wrapper: tune RF, then RFECV (group-based), then refit downstream RF on subset
        gs = GridSearchCV(rf(), RF_GRID, scoring="f1_weighted", cv=inner(seed)).fit(Xtr, ytr, groups=gtr)
        rfe = RFECV(rf(**gs.best_params_), step=1, cv=inner(seed), scoring="f1_weighted",
                    min_features_to_select=1).fit(Xtr, ytr, groups=gtr)
        chosen = np.where(rfe.support_)[0]
        sel["RF-RFECV"].append([F[i] for i in chosen])
        clf = rf(**gs.best_params_).fit(Xtr[:, chosen], ytr)
        rows.append(dict(rep=r, fold=f, method="RF-RFECV", k=len(chosen),
                         **scores(yte, clf.predict(Xte[:, chosen]), gte)))

        # embedded: tune GBT, rank by MDI, choose k with downstream RF
        gs = GridSearchCV(GradientBoostingClassifier(random_state=0, subsample=0.8), GBT_GRID,
                          scoring="f1_weighted", cv=inner(seed), n_jobs=-1).fit(Xtr, ytr, groups=gtr)
        gbt = gs.best_estimator_
        ranking = np.argsort(gbt.feature_importances_)[::-1]
        _, k, clf = fit_topk(Xtr, ytr, gtr, ranking, seed)
        chosen = ranking[:k]
        sel["GBT"].append([F[i] for i in chosen])
        rows.append(dict(rep=r, fold=f, method="GBT", k=k, **scores(yte, clf.predict(Xte[:, chosen]), gte)))
        pi = permutation_importance(gbt, Xte, yte, scoring="f1_weighted", n_repeats=5, random_state=0, n_jobs=-1)
        perm.append(dict(zip(F, pi.importances_mean)))
        print(f"rep {r} fold {f} done {time.time()-t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{out}/fold_scores.csv", index=False)
json.dump(sel, open(f"{out}/selections.json", "w"), indent=1)
pd.DataFrame(perm).mean().sort_values(ascending=False).to_csv(f"{out}/gbt_permutation_importance.csv")
print(res.groupby("method")[["k", "f1w", "f1m", "acc", "mouse_acc"]].agg(["mean", "std"]).round(3))

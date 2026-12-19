"""Moteur de sélection de variables (classification)."""
import csv, json, math, time, warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

warnings.filterwarnings("ignore")
SEED, _ALPHA, _TOL, _BUDGET = 42, 0.05, 0.02, 200
NOMS = ["target","class","label","y","classe","cible","outcome","species","status",
        "diagnostic","diagnosis","survived","churn","output","result"]
DATE = r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"


def read_csv(path):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                sample = f.read(20000)
            try:
                sep = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
            except csv.Error:
                first = sample.split("\n")[0]
                sep = max(",;\t", key=first.count)
            df = pd.read_csv(path, sep=sep, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    names, seen = [], set()
    for c in df.columns:
        base = name = str(c).replace("\ufeff", "").strip() or "col"
        i = 1
        while name in seen:
            name, i = f"{base}_{i}", i + 1
        seen.add(name)
        names.append(name)
    df.columns = names
    return df


def is_id(name, s):
    n = name.lower()
    named = n in ("id", "index", "unnamed: 0") or n.endswith("_id")
    return named and s.nunique() > 0.95 * s.count()


def valid_target(name, s):
    v = s.dropna()
    k = v.nunique()
    if is_id(name, v) or k < 2 or k > 20 or k > 0.5 * len(v):
        return False
    if pd.api.types.is_numeric_dtype(v):
        return bool((v % 1 == 0).all()) and not (v.is_monotonic_increasing and k > 10)
    return v.astype(str).str.match(DATE).mean() < 0.9


def inspect_csv(path):
    df = read_csv(path)
    by_name = {c.lower(): c for c in df.columns}
    cible = next((by_name[n] for n in NOMS if n in by_name and valid_target(by_name[n], df[by_name[n]])), None)
    if cible is None:
        cible = next((c for c in reversed(list(df.columns)) if valid_target(c, df[c])), "")
    return {"colonnes": list(df.columns), "cible": cible}


def prepare(df, target):
    J = []
    def log(e, d):
        J.append({"etape": e, "detail": d})
    if target not in df.columns:
        raise ValueError("Aucune cible de classification valide.")
    n0 = len(df)
    log("Noms de colonnes", f"{df.shape[1]} colonnes nettoyées ; cible : {target}")
    df = df.drop_duplicates()
    log("Doublons", f"{n0 - len(df)} ligne(s) supprimée(s)")
    n = len(df)
    df = df.dropna(subset=[target])
    y = df[target]
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > max(20, 0.05 * len(y)):
        raise ValueError("Cible continue : il s'agit d'une régression.")
    y = y.astype(str).str.strip()
    cnt = y.value_counts()
    keep = y.isin(cnt[cnt >= 2].index)
    df, y = df[keep], y[keep]
    if y.nunique() < 2 or y.nunique() > max(50, len(y) // 5) or len(y) < 20:
        raise ValueError("Il faut au moins 20 lignes et 2 classes exploitables.")
    y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
    log("Cible", f"{n - len(y)} ligne(s) retirée(s), {y.nunique()} classes encodées")

    X = df.drop(columns=[target]).copy()
    num, cat, dates, conv, bools, drop = [], [], [], [], [], []
    for c in X.columns:
        s = X[c]
        v = s.dropna()
        txt = v.astype(str).str.strip()
        if v.empty or txt.nunique() <= 1 or is_id(c, v):
            drop.append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            dates.append(c)
        elif pd.api.types.is_bool_dtype(s) or set(txt.str.lower()) <= {"true", "false"}:
            X[c] = s.map(lambda a: np.nan if pd.isna(a) else float(str(a).strip().lower() == "true"))
            bools.append(c)
            num.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            num.append(c)
        elif txt.str.match(DATE).mean() > 0.9:
            dates.append(c)
        elif pd.to_numeric(txt.str.replace(",", "."), errors="coerce").notna().mean() > 0.9:
            X[c] = pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")
            conv.append(c)
            num.append(c)
        elif txt.nunique() > 15 or txt.nunique() > 0.5 * len(txt):
            drop.append(c)
        else:
            X[c] = s.map(lambda a: np.nan if pd.isna(a) else str(a).strip()).astype(object)
            cat.append(c)
    log("Typage", f"{len(dates)} date(s) retirée(s), {len(conv)} texte(s) convertis, {len(bools)} booléen(s)")
    log("Colonnes non informatives", f"{len(drop)} retirée(s) : {', '.join(drop) or 'aucune'}")
    n_inf = int(np.isinf(X[num].to_numpy(dtype=float)).sum()) if num else 0
    X = X.replace([np.inf, -np.inf], np.nan)
    log("Valeurs infinies", f"{n_inf} remplacée(s)")

    test_n = max(math.ceil(0.3 * len(y)), y.nunique())
    try:
        parts = train_test_split(X, y, test_size=test_n, stratify=y, random_state=SEED)
    except ValueError:
        parts = train_test_split(X, y, test_size=test_n, random_state=SEED)
    Xtr, Xte, ytr, yte = parts
    log("Split Train / Test", f"{len(ytr)} / {len(yte)}")
    num = [c for c in num if Xtr[c].notna().any()]
    cat = [c for c in cat if Xtr[c].notna().any()]
    if not num + cat:
        raise ValueError("Aucune variable exploitable.")
    miss = int(Xtr[num + cat].isna().sum().sum() + Xte[num + cat].isna().sum().sum())
    A, B, names, clipped, n_cat = [], [], [], 0, 0
    a = b = None
    if num:
        imp = SimpleImputer(strategy="median")
        a, b = imp.fit_transform(Xtr[num]), imp.transform(Xte[num])
    if cat:
        imp = SimpleImputer(strategy="most_frequent")
        ca, cb = imp.fit_transform(Xtr[cat]), imp.transform(Xte[cat])
    log("Imputation (fit Train)", f"{miss} valeur(s) imputée(s)")
    if num:
        q1, q3 = np.percentile(a, [25, 75], axis=0)
        iqr = q3 - q1
        lo = np.where(iqr > 0, q1 - 1.5 * iqr, -np.inf)
        hi = np.where(iqr > 0, q3 + 1.5 * iqr, np.inf)
        clipped = int(((a < lo) | (a > hi)).sum() + ((b < lo) | (b > hi)).sum())
        a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
    log("Outliers IQR (fit Train)", f"{clipped} valeur(s) écrêtée(s) ; colonnes à IQR nul ignorées")
    if cat:
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ca, cb = oh.fit_transform(ca), oh.transform(cb)
        cat_names = list(oh.get_feature_names_out(cat))
        n_cat = len(cat_names)
    log("Encodage OneHot (fit Train)", f"{len(cat)} variable(s) vers {n_cat} colonne(s)")
    if num:
        sc = StandardScaler()
        A.append(sc.fit_transform(a))
        B.append(sc.transform(b))
        names += num
    if cat:
        A.append(ca)
        B.append(cb)
        names += cat_names
    log("Standardisation (fit Train)", f"{len(num)} variable(s) numérique(s)")
    A, B = np.hstack(A), np.hstack(B)
    ok = A.std(axis=0) > 1e-12
    if not ok.any():
        raise ValueError("Toutes les variables sont constantes.")
    log("Variance nulle", f"{int((~ok).sum())} colonne(s) retirée(s)")
    return (A[:, ok], B[:, ok], ytr.to_numpy(), yte.to_numpy(),
            [m for m, k in zip(names, ok) if k], J, n0)


# ---------- Évaluation ----------
class Evaluator:
    def __init__(self, X, y):
        self.y_all = y
        if len(y) > 1000:
            strat = y if np.unique(y, return_counts=True)[1].min() >= 2 else None
            X, _, y, _ = train_test_split(X, y, train_size=1000, stratify=strat, random_state=SEED)
        self.X, self.y, self.D, self.cache = X, y, X.shape[1], {}
        k = int(min(3, np.unique(y, return_counts=True)[1].min()))
        cv = StratifiedKFold(k, shuffle=True, random_state=SEED) if k >= 2 else KFold(3, shuffle=True, random_state=SEED)
        if len(self.y_all) <= 250:
            self.folds = list(cv.split(X, y))
        else:
            st = y if np.unique(y, return_counts=True)[1].min() >= 2 else None
            self.folds = [train_test_split(np.arange(len(y)), test_size=0.25, stratify=st, random_state=SEED)]
        self.base = self.acc(tuple(range(self.D)))

    def acc(self, idx):
        if idx not in self.cache:
            cols, scores = list(idx), []
            for tr, va in self.folds:
                if len(np.unique(self.y[tr])) < 2:
                    continue
                m = LogisticRegression(max_iter=200).fit(self.X[np.ix_(tr, cols)], self.y[tr])
                scores.append(m.score(self.X[np.ix_(va, cols)], self.y[va]))
            self.cache[idx] = float(np.mean(scores)) if scores else 0.0
        return self.cache[idx]

    def z(self, idx):
        if not idx:
            return -2.0
        a = self.acc(idx)
        if a < self.base - _TOL - 1e-12:
            return a - 1.0  # infaisable
        return a - _ALPHA * len(idx) / self.D


class Tracker:
    """Meilleure solution faisable (départ : toutes les variables)."""
    def __init__(self, ev):
        self.ev = ev
        self.best = tuple(range(ev.D))
        self.z = ev.base - _ALPHA
        self.curve = []

    def test(self, idx):
        z = self.ev.z(idx)
        if z > self.z:
            self.best, self.z = idx, z
        self.curve.append(self.ev.acc(self.best))
        return z


# ---------- Les 3 méthodes ----------
def branch_and_bound(ev, mi, limit=90):
    t, start, done = Tracker(ev), time.time(), True
    pool = range(ev.D) if ev.D <= 13 else sorted(np.argsort(mi)[::-1][:12].tolist())
    for k in range(1, len(pool) + 1):
        # Borne : avec k variables, Z <= 1 - alpha*k/D. Au-delà, élagage.
        if 1 - _ALPHA * k / ev.D <= t.z:
            break
        for c in combinations(pool, k):
            if time.time() - start > limit:
                done = False
                break
            t.test(tuple(int(i) for i in c))
        if not done:
            break
    return t, done


def greedy(ev, mi, limit=60):
    t, start = Tracker(ev), time.time()
    sel, rest, stall = [], [int(i) for i in np.argsort(mi)[::-1]], 0
    while rest and stall < 4 and time.time() - start < limit:
        before = t.z
        scores = [(t.test(tuple(sorted(sel + [j]))), j) for j in rest[:10]]
        j = max(scores, key=lambda s: s[0])[1]
        sel.append(j)
        rest.remove(j)
        stall = 0 if t.z > before or len(t.best) == ev.D else stall + 1
    return t


def genetic(ev, mi, limit=60):
    rng, D, t, start = np.random.default_rng(SEED), ev.D, Tracker(ev), time.time()
    seen, pop_n = {}, 20

    def fit(mask):
        if not mask.any():
            mask[rng.integers(D)] = True
        key = tuple(np.flatnonzero(mask).tolist())
        if key not in seen:
            seen[key] = t.test(key)
        return seen[key]

    pop = [rng.random(D) < p for p in rng.uniform(0.4, 0.9, pop_n)]
    scores = [fit(m) for m in pop]
    stall = 0
    for _ in range(100):
        if len(seen) >= _BUDGET or time.time() - start > limit:
            break
        before = t.z
        order = np.argsort(scores)[::-1]
        new = [pop[i].copy() for i in order[:2]]
        rate = min(0.3, max(1 / D, 0.02) * (1 + stall))
        while len(new) < pop_n:
            a, b = (pop[max(rng.choice(pop_n, 3), key=lambda i: scores[i])] for _ in range(2))
            child = np.where(rng.random(D) < 0.5, a, b)
            new.append(child ^ (rng.random(D) < rate))
        pop, scores = new, [fit(m) for m in new]
        stall = 0 if t.z > before else stall + 1
    return t


# ---------- Pipeline ----------
def train_models(Xtr, ytr, Xte, yte):
    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "Random Forest": RandomForestClassifier(100, random_state=SEED),
              "KNN": KNeighborsClassifier(5)}
    rows = []
    for name, m in models.items():
        s = time.perf_counter()
        m.fit(Xtr, ytr)
        ms = (time.perf_counter() - s) * 1000
        p = m.predict(Xte)
        rows.append({"modele": name, "accuracy": accuracy_score(yte, p),
                     "f1": f1_score(yte, p, average="weighted"), "temps_ms": ms})
    return rows


def clean_json(o):
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def run_pipeline(path, target, out_path):
    Xtr, Xte, ytr, yte, names, journal, n0 = prepare(read_csv(path), target)
    D = len(names)
    base = train_models(Xtr, ytr, Xte, yte)
    s = time.perf_counter()
    ev = Evaluator(Xtr, ytr)
    eval_s = time.perf_counter() - s
    mi = mutual_info_classif(ev.X, ev.y, random_state=SEED)
    exact = "Exacte : Branch & Bound" + (" (Top-12)" if D > 13 else "")
    algos = [(exact, branch_and_bound), ("Heuristique : Forward Greedy", greedy),
             ("Métaheuristique : Algorithme Génétique (GA)", genetic)]
    methods, compare, ranks, sel_idx = [], [], [], {}
    for name, fn in algos:
        ev.cache = {}
        s, note, status = time.perf_counter(), "", "Terminé"
        res = fn(ev, mi)
        if fn is branch_and_bound:
            t, done = res
            status = ("Optimum global certifié" if D <= 13 else "Exploration restreinte terminée") if done else "Temps limite atteint"
            if D > 13:
                est = math.log10(eval_s) + D * math.log10(2) - math.log10(31536000)
                note = f"Explosion combinatoire : force brute estimée à 10^{est:.1f} années."
        else:
            t = res
        dur = time.perf_counter() - s
        idx = list(t.best)
        acc = ev.acc(t.best)
        n_ev = len(ev.cache)
        sel = [names[i] for i in idx]
        assert len(idx) == len(sel)
        sel_idx[name] = idx
        Xtr_sel, Xte_sel = Xtr[:, idx], Xte[:, idx]  # mêmes colonnes, même ordre
        assert Xtr_sel.shape[1] == Xte_sel.shape[1] == len(sel)
        if len(idx) == D:
            note += " Aucune réduction retenue : jeu complet conservé."
        ranks.append((t.z, -len(idx), acc, -dur, name))
        methods.append({"methode": name, "statut": status, "note": note.strip(), "k": len(idx),
                        "reduction": 100 * (1 - len(idx) / D), "precision_val": 100 * acc,
                        "temps_s": dur, "courbe": [100 * v for v in (t.curve or [ev.base])],
                        "variables": sel, "evals": n_ev})
        for b, a in zip(base, train_models(Xtr_sel, ytr, Xte_sel, yte)):
            compare.append({"modele": b["modele"], "methode": name, "k": len(idx),
                            **{f"{k}_avant": b[k] for k in ("accuracy", "f1", "temps_ms")},
                            **{f"{k}_apres": a[k] for k in ("accuracy", "f1", "temps_ms")}})
    opt = max(ranks)[-1]
    oi = sel_idx[opt]
    tp = pd.DataFrame(Xte[:8][:, oi], columns=[names[i] for i in oi]).round(3)
    tp['y_test'] = yte[:8]
    opt_prev = tp.to_dict('records')
    preview = pd.DataFrame(Xtr[:8], columns=names).round(3).to_dict("records")
    out = {"lignes_brut": n0, "lignes": len(ytr) + len(yte), "train": len(ytr), "test": len(yte),
           "D": D, "cible": target, "journal": journal, "apercu": preview, "baseline": base,
           "methodes": methods, "comparaison": compare, "optimale": opt, "test_opt_preview": opt_prev}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(clean_json(out), f, ensure_ascii=False, allow_nan=False)
    return True
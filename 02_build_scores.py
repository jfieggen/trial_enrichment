#!/usr/bin/env python3
"""
02_build_scores.py — Train disease-specific Proteomic Risk Scores (ProRS).

For each of 11 diseases:
  1. Fit elastic-net Cox (L1/L2) on ~3000 Olink proteins in the TRAINING set.
  2. Select alpha via 5-fold CV (maximise C-index).
  3. Compute ProRS (linear predictor) on train and test sets.
  4. Fit a Combined score (Cox on PRS + ProRS) on training set.
  5. Save models, coefficients, and scores.

All scores are z-standardised using TRAINING-set moments.
"""

import os, json, time, warnings, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


# PATHS

BASE = ""
PHENO_DIR  = os.path.join(BASE, "output", "01_phenotypes")
OUT_DIR    = os.path.join(BASE, "output", "02_scores")
os.makedirs(OUT_DIR, exist_ok=True)

PROT_TRAIN = ""
PROT_TEST  = ""

# Columns to drop when identifying protein features
NON_PROTEIN_COLS = {
    "ID", "eid", "PRO_PlateSampleRun", "TEU_BaC_AgeAtRec", "BaC_Sex",
    "PRO_Consort_Participant", "PRO_WellSampleRun", "PRO_NProteinMeasured",
    "ins_index",
}

DISEASES = ["CAD", "T2D", "AF", "BC", "CRC", "PC", "CD", "VTE", "ISS", "AD"]

SEED = 42
CV_FOLDS = 5


# HELPERS

def get_protein_cols(df):
    """Identify protein measurement columns."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    drop_patterns = ["_status", "_time", "_prevalent"]
    keep = []
    for c in numeric:
        if c in NON_PROTEIN_COLS:
            continue
        if any(c.endswith(p) for p in drop_patterns):
            continue
        keep.append(c)
    return keep


def fit_coxnet_cv(X, y_struct, n_folds=5, seed=42):
    """
    Fit elastic-net Cox with CV for alpha selection.
    Returns: best estimator, best alpha, CV C-index, coefficients.
    """
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored

    # Fit once to get alpha path
    init = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01,
                                   max_iter=100000, tol=1e-7)
    init.fit(X, y_struct)
    alphas = init.alphas_

    # CV
    event_col = y_struct["event"]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_scores = np.zeros(len(alphas))

    for tr_idx, val_idx in skf.split(X, event_col):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_struct[tr_idx], y_struct[val_idx]

        est = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=alphas,
                                      max_iter=100000, tol=1e-7)
        est.fit(X_tr, y_tr)

        for i, a in enumerate(alphas):
            risk = X_val.values @ est.coef_[:, i]
            try:
                c = concordance_index_censored(y_val["event"], y_val["time"], risk)[0]
            except Exception:
                c = 0.5
            cv_scores[i] += c

    cv_scores /= n_folds
    best_idx = np.argmax(cv_scores)
    best_alpha = alphas[best_idx]
    best_c = cv_scores[best_idx]

    # Refit on full data at best alpha
    final = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[best_alpha],
                                    max_iter=100000, tol=1e-7)
    final.fit(X, y_struct)
    coefs = final.coef_[:, 0]

    return final, best_alpha, best_c, coefs


# MAIN

def main():
    print("=" * 70)
    print("STEP 2: BUILD PROTEOMIC RISK SCORES")
    print("=" * 70)

    # --- Check sksurv ---
    try:
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.metrics import concordance_index_censored
    except ImportError:
        print("FATAL: scikit-survival not installed.")
        print("  pip install scikit-survival")
        return

    # --- Load phenotypes and PRS ---
    print("\nLoading phenotypes and PRS...")
    pheno = pd.read_csv(os.path.join(PHENO_DIR, "phenotypes.csv"), low_memory=False)
    prs   = pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)
    pheno = pheno.merge(prs, on="eid", how="left")
    print(f"  Phenotypes: {len(pheno):,} rows")

    # --- Load proteomics ---
    print("\nLoading proteomics (imputed)...")
    prot_train_raw = pd.read_csv(PROT_TRAIN, low_memory=False)
    prot_test_raw  = pd.read_csv(PROT_TEST, low_memory=False)

    # Identify protein columns from train
    protein_cols = get_protein_cols(prot_train_raw)
    print(f"  Protein features: {len(protein_cols)}")
    print(f"  Train: {len(prot_train_raw):,}  |  Test: {len(prot_test_raw):,}")

    # Rename ID if needed
    id_col = "ID" if "ID" in prot_train_raw.columns else "eid"
    prot_train_raw = prot_train_raw.rename(columns={id_col: "eid"})
    prot_test_raw  = prot_test_raw.rename(columns={id_col: "eid"})

    # Merge proteomics with phenotypes
    train_df = prot_train_raw[["eid"] + protein_cols].merge(pheno, on="eid", how="inner")
    test_df  = prot_test_raw[["eid"] + protein_cols].merge(pheno, on="eid", how="inner")
    print(f"  After merge — Train: {len(train_df):,}  |  Test: {len(test_df):,}")

    # --- Score storage ---
    train_scores = train_df[["eid"]].copy()
    test_scores  = test_df[["eid"]].copy()
    all_coefs = []
    perf_rows = []

    # --- Fit ProRS for each disease ---
    for dname in DISEASES:
        stat_col = f"{dname}_status"
        time_col = f"{dname}_time"

        if stat_col not in train_df.columns:
            print(f"\n  SKIP {dname}: columns not found")
            continue

        print(f"\n{'='*50}")
        print(f"  {dname}")
        print(f"{'='*50}")

        # Eligible subset: not prevalent (status is not NaN)
        tr_mask = train_df[stat_col].notna() & train_df[time_col].notna()
        tr_sub = train_df[tr_mask].copy()

        n_events = int(tr_sub[stat_col].sum())
        print(f"  Training: {len(tr_sub):,} eligible, {n_events} events")

        if n_events < 20:
            print(f"  SKIP: too few events ({n_events})")
            continue

        # Prepare survival outcome
        y_struct = np.array(
            [(bool(e), float(t)) for e, t in
             zip(tr_sub[stat_col], tr_sub[time_col])],
            dtype=[("event", bool), ("time", float)]
        )

        # Scale proteins
        X_train = tr_sub[protein_cols].copy()
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=protein_cols, index=X_train.index
        )
        # Replace any remaining NaN with 0
        X_train_scaled = X_train_scaled.fillna(0)

        # Fit elastic-net Cox
        t0 = time.time()
        try:
            model, best_alpha, cv_c, coefs = fit_coxnet_cv(
                X_train_scaled, y_struct, n_folds=CV_FOLDS, seed=SEED
            )
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        elapsed = time.time() - t0

        n_nonzero = int((np.abs(coefs) > 0).sum())
        print(f"  alpha={best_alpha:.6f}, CV C-index={cv_c:.4f}, "
              f"n_nonzero={n_nonzero}, time={elapsed:.0f}s")

        if n_nonzero == 0:
            print(f"  SKIP: all coefficients zeroed")
            continue

        # --- Compute ProRS on train (ALL train rows, not just eligible) ---
        X_all_train = train_df[protein_cols].copy()
        X_all_train_sc = pd.DataFrame(
            scaler.transform(X_all_train), columns=protein_cols, index=X_all_train.index
        ).fillna(0)
        prors_train = X_all_train_sc.values @ coefs

        # Z-standardise using train moments
        prors_mu = np.nanmean(prors_train)
        prors_sd = np.nanstd(prors_train)
        if prors_sd < 1e-10:
            prors_sd = 1.0
        prors_train_z = (prors_train - prors_mu) / prors_sd
        train_scores[f"ProRS_{dname}"] = prors_train_z

        # --- Compute ProRS on test ---
        X_all_test = test_df[protein_cols].copy()
        X_all_test_sc = pd.DataFrame(
            scaler.transform(X_all_test), columns=protein_cols, index=X_all_test.index
        ).fillna(0)
        prors_test = X_all_test_sc.values @ coefs
        prors_test_z = (prors_test - prors_mu) / prors_sd
        test_scores[f"ProRS_{dname}"] = prors_test_z

        # --- Combined score: Cox(PRS + ProRS) on training eligible subset ---
        prs_col = f"PRS_{dname}"
        if prs_col in tr_sub.columns and tr_sub[prs_col].notna().sum() > 100:
            combo_mask = tr_sub[prs_col].notna()
            combo_sub = tr_sub[combo_mask].copy()
            combo_y = y_struct[combo_mask.values]

            combo_X = pd.DataFrame({
                "PRS":  combo_sub[prs_col].values,
                "ProRS": prors_train_z[tr_mask.values][combo_mask.values],
            }, index=combo_sub.index)

            from sksurv.linear_model import CoxPHSurvivalAnalysis
            try:
                combo_cox = CoxPHSurvivalAnalysis()
                combo_cox.fit(combo_X, combo_y)
                w_prs  = combo_cox.coef_[0]
                w_prors = combo_cox.coef_[1]
                print(f"  Combined weights: PRS={w_prs:.3f}, ProRS={w_prors:.3f}")

                # Apply to all train
                comb_train = (w_prs * train_df[prs_col].fillna(0).values +
                              w_prors * prors_train_z)
                c_mu, c_sd = np.nanmean(comb_train), np.nanstd(comb_train)
                if c_sd < 1e-10: c_sd = 1.0
                train_scores[f"Combined_{dname}"] = (comb_train - c_mu) / c_sd

                # Apply to test
                comb_test = (w_prs * test_df[prs_col].fillna(0).values +
                             w_prors * prors_test_z)
                test_scores[f"Combined_{dname}"] = (comb_test - c_mu) / c_sd

            except Exception as e:
                print(f"  Combined model failed: {e}")
                # Fallback: simple average
                train_scores[f"Combined_{dname}"] = (
                    train_df[prs_col].fillna(0).values + prors_train_z) / 2
                test_scores[f"Combined_{dname}"] = (
                    test_df[prs_col].fillna(0).values + prors_test_z) / 2
        else:
            print(f"  No PRS available for {dname} — skipping combined score")

        # --- Save coefficients ---
        for i, feat in enumerate(protein_cols):
            if abs(coefs[i]) > 0:
                all_coefs.append({
                    "disease": dname, "feature": feat,
                    "coefficient": coefs[i],
                })

        # --- Save model ---
        model_bundle = {
            "disease": dname,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "protein_cols": protein_cols,
            "coefs": coefs,
            "best_alpha": best_alpha,
            "prors_mu": prors_mu,
            "prors_sd": prors_sd,
        }
        with open(os.path.join(OUT_DIR, f"model_{dname}.pkl"), "wb") as f:
            pickle.dump(model_bundle, f)

        perf_rows.append({
            "disease": dname,
            "cv_c_index": round(cv_c, 4),
            "best_alpha": best_alpha,
            "n_nonzero_features": n_nonzero,
            "n_train_eligible": len(tr_sub),
            "n_events_train": n_events,
        })

    # --- Save ---
    print("\n" + "=" * 70)
    print("SAVING")
    print("=" * 70)

    train_scores.to_csv(os.path.join(OUT_DIR, "scores_train.csv"), index=False)
    test_scores.to_csv(os.path.join(OUT_DIR, "scores_test.csv"), index=False)
    print(f"  scores_train: {train_scores.shape}")
    print(f"  scores_test:  {test_scores.shape}")

    if all_coefs:
        pd.DataFrame(all_coefs).to_csv(
            os.path.join(OUT_DIR, "prors_coefficients.csv"), index=False)

    if perf_rows:
        pd.DataFrame(perf_rows).to_csv(
            os.path.join(OUT_DIR, "prors_performance.csv"), index=False)

    print("\nDone.")


if __name__ == "__main__":
    main()

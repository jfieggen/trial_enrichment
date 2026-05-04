# Trial-enrichment with polygenic and proteomic risk scores

Code accompanying the manuscript *"Theoretical promise and practical limits of proteomic risk scores for prognostic trial enrichment across ten diseases"*.

We assess whether prognostic enrichment with polygenic risk scores (PRS), proteomic risk scores (ProRS), and a combined PRS+ProRS score reduces the sample size required for clinical trials across 10 diseases in UK Biobank. The pipeline pairs a theoretical enrichment analysis (fixed HR, Schoenfeld log-rank) with three real-world supportive analyses that re-estimate observed hazard ratios in protective genetic variants, an accelerometer-measured behavioural exposure, and an active-comparator target-trial emulation of antihypertensive drug class.

---

## Repository layout

```
01_phenotyping.py              Disease endpoints, prevalent-case exclusion, baseline covariates
02_build_scores.py             Train per-disease elastic-net Cox proteomic risk scores; build PRS+ProRS combined
03b_enrichment_survival_ss.py  Theoretical (fixed-HR) enrichment analysis with bootstrap CIs
04b_trial_emulation.py         Genetic mechanism analysis (PCSK9, APOE, PPARG, IL23R)
04c_activity_enrichment.py     Accelerometer MVPA → all-cause mortality across CAD enrichment strata
04d_tte_analyses.py            Target-trial emulation: RAAS vs CCB → incident CAD (IPTW)
05_combined_figure.py          Combined Figure 5 (genetic + behavioural + pharmacological panels)
06_source_data.py              Source-data tables (S5, S6) for the combined figure
07_supplement.py               Supplementary figures S1–S4 (discrimination, correlation, calibration, KM by quartile)
08_sensitivity.py              Sensitivity analyses A, B, D, E
08a_heatmaps.py                Clinical-vs-score-vs-combined model comparison heatmap
_shared_enrichment.py          Shared methodology: KM, Schoenfeld N/arm, stratum definitions, admin censor
```

The numbering reflects execution order. Steps `04a–d`, `07`, `08`, and
`08a` can run independently after `03b` provided their direct inputs exist.

---

## Pipeline

```
                              01_phenotyping
                                    |
                            02_build_scores
                                    |
                       +------------+------------+
                       |                         |
                  03b_enrichment       04a_extract_snps (variants)
                       |                         |
                       |            +------------+------------+
                       |            |            |            |
                       |        04b_trial    04c_activity  04d_tte
                       |        emulation    enrichment    analyses
                       |            |            |            |
                       |            +------+-----+------------+
                       |                   |
                       |             05_combined_figure
                       |                   |
                       |             06_source_data
                       |
       +---------------+---------------+
       |               |               |
   07_supplement   08_sensitivity   08a_heatmaps
```

---

## Inputs

The scripts read several UK Biobank tables. Paths are defined as constants
near the top of each script and need to be repointed for any other host
environment. The required inputs are:

- **UKB main dataset (showcase):** baseline date, age, sex, BMI, smoking,
  Townsend index, blood pressure, lipid panel, HbA1c, creatinine, ethnicity,
  PRS fields (data category 301), self-reported illness arrays (20002,
  100074), family-history arrays (20107/20110/20111), accelerometer
  Category 1011, antihypertensive vascular field 6150, and a few others.
  See per-script field maps.
- **Hospital Data:** ICD-10/ICD-9 diagnosis with date,
  in long format.
- **Cancer registry:** ICD-10 with date of diagnosis.
- **Death registry:** date of death.
- **GP scripts:** prescription-level data with BNF code and
  drug name. Used only by `04d`.
- **Imputed genotypes (BGEN + sample):** for `04a` plink2 extraction.
- **Olink proteomics (instance 0, KNN-imputed):** train/test splits used
  for ProRS training.
- **Withdrawals list:** applied at every step.

---

## Reproducing the analysis

1. Repoint the path constants at the top of each script to your local
   data layout. There is no central config; constants are defined in each
   script for transparency.
2. Run `01_phenotyping.py` to produce `phenotypes.csv` and `prs_values.csv`.
3. Run `02_build_scores.py` to produce per-disease ProRS models and
   z-standardised score CSVs (train + test).
4. Run `03b_enrichment_survival_ss.py` for the theoretical fixed-HR
   analysis.
5. Run `04a_extract_snps.sh` (plink2) to extract dosages for the four
   protective variants.
6. Run `04b_trial_emulation.py`, `04c_activity_enrichment.py`, and
   `04d_tte_analyses.py`.
7. Run `05_combined_figure.py` for the headline combined figure, and
   `06_source_data.py` for source-data tables S5 and S6.
8. Run `07_supplement.py`, `08_sensitivity.py`, and `08a_heatmaps.py` for
   supplementary outputs.


---

## Data availability

This code analyses individual-level UK Biobank data, which is not included
in the repository. Approved researchers can apply for access via the
UK Biobank.


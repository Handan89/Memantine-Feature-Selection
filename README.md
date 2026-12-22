# Filter, Wrapper and Embedded Feature Selection for Mice Protein Expression

Code and results for the article:

> Kulan, H. A Comparative Assessment of Filter, Wrapper, and Embedded Feature Selection Methods for Mice Protein Expression Analysis. *Applied Sciences* (submitted).

The study compares three feature selection methods on cortical protein data from a Down syndrome mouse model (Ts65Dn) treated with memantine:

- **Filter:** ANOVA F-test
- **Wrapper:** Random Forest recursive feature elimination with cross-validation (RF-RFECV)
- **Embedded:** Gradient Boosting Trees (GBT)

Each mouse has 15 replicate measurements. All analyses therefore use nested cross-validation grouped by mouse, so that all replicates of a mouse stay in the same fold. Missing values are filled inside each training fold with the protein median, without using class labels.

## Data

The analysis uses the **Mice Protein Expression** dataset from the UCI Machine Learning Repository:

https://doi.org/10.24432/C50S3Z

Download the file `Data_Cortex_Nuclear.xls` and place it in the same folder as the code. The dataset contains:

- 77 proteins measured in the nuclear fraction of the cortex
- 72 mice (38 control, 34 Ts65Dn)
- 15 measurements per protein per mouse (1080 rows)
- 8 classes defined by genotype, treatment (memantine or saline) and behavior (context-shock or shock-context)

The mouse ID is taken from the first part of the `MouseID` column (for example, `309` in `309_1`).

## Files

| File | Description |
|---|---|
| `fs_nested_grouped_cv.py` | Main analysis: nested, mouse-grouped cross-validation of the three methods and the full-protein baseline |
| `analyse_results.py` | Summarizes the results: performance, stability (Jaccard and Nogueira indices), consensus subsets and overlap |
| `results_nested_grouped_cv.xlsx` | Results reported in the article (fold scores, performance, stability, selection frequencies, permutation importance) |
| `Figure1_performance.png` | Weighted F1-score of each feature set |
| `Figure2_selection_frequency.png` | Selection frequency of the consensus proteins |

## Requirements

Python 3.10 or later with:

```
pip install numpy pandas scikit-learn scipy xlrd openpyxl matplotlib
```

The results in the article were produced with Python 3.13, scikit-learn 1.9.1, pandas 3.0 and NumPy 2.5. `xlrd` is needed to read the `.xls` file.

## Usage

1. Run the main analysis (three repeats of three-fold outer cross-validation):

   ```
   python fs_nested_grouped_cv.py Data_Cortex_Nuclear.xls results 3
   ```

   This writes `fold_scores.csv`, `selections.json` and `gbt_permutation_importance.csv` to the `results` folder. The run takes about 30–40 minutes on a standard laptop.

2. Summarize the results:

   ```
   python analyse_results.py results Data_Cortex_Nuclear.xls
   ```

   This prints the performance and stability tables and writes `performance.csv`, `stability.csv`, `selection_frequency.csv` and `consensus.json`.

All random seeds are fixed (outer splits: 100–102; models: `random_state = 0`), so the results should match those in the article.

## Main results

| Feature set | Proteins (median) | Weighted F1 (mean ± SD) |
|---|---|---|
| All proteins | 77 | 0.552 ± 0.068 |
| ANOVA | 40 | 0.568 ± 0.062 |
| RF-RFECV | 51 | 0.541 ± 0.055 |
| GBT | 30 | 0.547 ± 0.075 |

With row-level splits, where replicates of the same mouse appear in both training and test sets, the weighted F1-score rises to 0.98. The three methods shared 18 proteins: APP, ARC, BRAF, CaNA, DYRK1A, IL1B, ITSN1, P38, pCAMKII, pERK, pGSK3B, pMTOR, pNUMB, pP70S6, pPKCAB, pPKCG, SOD1 and Ubiquitin.

## License

This code is released under the MIT License. See `LICENSE` for details.

## Contact

Handan Kulan, Computer Science and Technology Department, Yeditepe University, Istanbul, Türkiye
handan.kulan@yeditepe.edu.tr

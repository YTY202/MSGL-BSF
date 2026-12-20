# MSGL–BSF Metabolite–Disease Atlas

English query website with independent Full benchmark and SMDD data, scores, record filters, network views and CSV export.

Full benchmark: 265 diseases, 2,315 metabolites and 613,475 original scores.
SMDD: 205 diseases, 876 metabolites, 179,580 scores and 3,076 recorded pairs.

SMDD names follow index 0–204 and 0–875 in disease_metadata(1).csv and metabolite_metadata(1).csv. Prediction values come from prediction_metabolite_disease_matrix.xlsx. The unlabelled extra column disease_205 is excluded at the owner's request. The alternative 265-column tensor (2).csv is not used.

Recorded/Unrecorded labels follow the 1/0 values in dis_meta_association_matrix.xlsx, with indexed metabolite rows and indexed disease columns. This keeps scores, entity names and labels within the same complete SMDD dataset.

Shared metabolites across multiple diseases takes the top 15 scored metabolites independently for each selected disease and displays those present in at least two lists. All eight study diseases exist in this SMDD catalog. Tables and CSV preserve disease ranks, scores and recorded status. Introductory text is supplied by the data owner.

Open index.html with all assets in one directory, or host with GitHub Pages. shared-metabolites.html is the multi-disease analysis page.

The supplied overview image appears between the study description and disease-selection controls. It opens at full size in a separate tab. Its supplied counts are distinguished from the dynamic current-score overlap calculation.

2026-12-09 update: SMDD uses tensor (2).csv, keeping only disease columns that match the supplied association matrix by MeSH ID. The remaining 114 disease entries, 876 metabolites and 99,864 scores have complete 1/0 labels (2,103 recorded pairs); unsupported disease columns are omitted. Original matrix order is preserved within the retained entries. All eight shared-analysis diseases remain. No unknown record statuses are shown. Shared-page dataset badge is omitted, explanatory text is justified, and brand links carry the supplied tooltip.

SMDD dataset totals are fixed authoritative statistics: 205 diseases, 876 metabolites and 3,076 associations. These totals are independent of the currently matched prediction catalog. This display-only correction preserves all current prediction scores and query data.

Shared-network layout places diseases centrally and alternates metabolite nodes between left and right columns. The results table groups rows by disease and sorts within each group by rank; CSV exports follow the same disease-first order.

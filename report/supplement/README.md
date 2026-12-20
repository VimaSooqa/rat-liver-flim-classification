# Reproducing the report

Run the commands below from the repository root with the [project dependencies](../../requirements.txt) installed. Place the [original CSV](https://zenodo.org/records/19678567) at `data/raw/liver_FLIM_data.csv` or run the notebook through the data download step.

~~~sh
python report/supplement/reproduce.py .
~~~

This command checks the CSV digest, verifies the three original outer partitions against stored predictions, reconstructs the tied votes in prefix fold 5 and compares all ten paired balanced accuracy intervals with the saved endpoints. It regenerates the split, field sensitivity and bootstrap files here. The underlying [prediction tables](../../results/metrics/) and tissue labels stay unchanged.

## Optional figures and timing

~~~sh
python report/supplement/charts.py . report/figures
python report/supplement/timing.py data/raw/liver_FLIM_data.csv
~~~

The first command replaces six figures in the report. The second runs the five search grids on one split and replaces timing.csv with local measurements. Use a separate working copy to retain the published files.

## Files

- [Study configuration](../../results/analysis_configuration.json) records the data, estimator settings and software versions. [Ordered grids](ordered_grids.json) list the final candidates in tie-breaking order, reconstructed from the notebook.
- folds.csv uses zero-based source rows. Each design column names the outer test fold. Design_inner_i gives the validation fold inside outer training set i, with zero for outer test rows. Merged attaches the unmatched field to prefix 16.
- split_counts.csv lists all 60 inner partitions with seeds and class counts for validation. The first 45 correspond to Appendix D.
- prefix_confusions.csv gives true class by row and predicted class by column. Prefixes are strings, including unknown.
- bootstrap_counts.csv.gz holds 10,000 multiplicity vectors. Column headers identify prefixes. Each draw sums to 26. The valid flag requires all three classes. The script compares all ten paired balanced accuracy intervals with the stored endpoints.
- field_sensitivity.csv omits the 83 disputed cells only when scoring. The weekly metric averages recall over the two pathology classes. The other rows average all three classes. Changes are in percentage points.
- timing.csv contains measured seconds for the first inner split of prefix fold 1. The estimate in the report extrapolates from this split and adds a refit allowance. No full-run time was measured.

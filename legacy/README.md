# Legacy code (reference only)

The original Colab work, kept so we can compare old and new signals. It is **not** run by anything.

* `main_colab.py`: the Colab weekly golden cross scanner and Xero study (needs Colab: `!pip`, `google.colab`)
* `GOLDEN_CROSS_Weekly.ipynb`: the original notebook
* `README_original.md`: the first README

Known issues fixed in the new package (`src/asx_signals`):

* The `Signal` column was only ever set to 1, so sell alerts could never fire
* The crossover and the engulfing candle had to land in the same week, so alerts almost never fired
* Unadjusted `Close` was used for signals (`cleaned_data` was built but never used)
* The support/resistance code used `rolling(center=True)`, which looks at future bars
* The 5/55 windows were chosen and tested on the same Xero history (in-sample), so the 5.59x figure is a best case
* The ticker list had duplicates (EGR, IOP)

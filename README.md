### Figures & Analysis Pipeline

* **Figure 1:** `Figure 1 and 2/Figure 1.py`
* **Figure 2:** `Figure 1 and 2/Figure 2.py`
* **Figure 3 & Supplementary Figures S1–S4:** `Figure 3 and S1 to S4/Figure 3_modified_radar.py`
  * *Dependencies:* `pvclust.py` (located in the same directory)
  * *Atlas Segmentations:* Generated using `plot_brain.py`
  * *Note:* Supplementary Figures S1 through S4 are also generated via `Figure 3_modified_radar.py`
* **Figure 4:** `Figure 4/Figure 4.py`
  * *Model Generation:* Uses `machine_learning_model.py` to obtain the model for Nested LOOCV

---

### Data & Preprocessing Scripts

* **`Asymmetry All Dataframe.xlsx`:** Located on the shared drive.
* **`METRIC_gendf.py`:** Attached script used to generate the dataframe.
  * *Inputs:* `asymm_labels.xlsx`, `behavioral_data.xlsx`, and DTI metric outputs from `METRIC_index_comp.py`.
* **`METRIC_index_comp.py`:** Generates DTI metric measurements.
  * *Inputs:* `asymm_labels.xlsx`, `METRIC wk_DTI_SS_atlas_labels.nii`, and `all_METRIC_skeletonised_wk.nii.gz`.

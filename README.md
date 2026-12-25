# DANT UI

[简体中文](README_CN.md)

DANT UI is a desktop app for checking whether signals from different recordings belong to the same neuron. Compare waveforms, recording locations and firing patterns to review and correct DANT’s matches.

A **unit** is a set of electrical signals attributed to one neuron in a single recording. DANT groups units that may come from the same neuron into a **cluster**.

## Quick start

You’ll need [Conda](https://docs.conda.io/) and a dataset exported for DANT review. Download or clone this repository, then open a terminal in the folder containing `myapp.py`.

```sh
conda create -n dant-ui python=3.11
conda activate dant-ui
python -m pip install -r requirements.txt
python myapp.py
```

For later launches, run `conda activate dant-ui` and `python myapp.py` from the same folder.

Click **Select folder**, choose the folder containing both `DANT_Curation/` and `PETH_Figs/`, then click **Load data**.

## Review a dataset

1. **Splitting** — Check whether a cluster contains units from different neurons. Click diagonal cells in either similarity matrix to select the units to move, then click **Split**.
2. **Merging** — Select a candidate from the table. Click a score to inspect the two units that produced it. **Merge** joins the two clusters in full. Gray rows are blocked because both clusters contain a unit from the same recording.
3. **Revisit uncertain cases** — Press **Space** to set a cluster aside. Choose **Deferred only** from the menu beside **Next** to return to it.

Scroll to zoom and drag to pan. On a location dot or a firing rate curve, left-click to select **Unit 1** and right-click to select **Unit 2**.

**Next only browses.** Confirming records a decision without changing the grouping.

| Control | Action |
| --- | --- |
| → or D | Finish reviewing the current cluster and advance |
| ← or A | Go back without confirming |
| Enter | In Splitting, confirm the cluster. In Merging, mark only the current comparison as reviewed. |
| Ctrl+Z | Undo the latest split or merge on its tab |
| Ctrl+S | Save changes and progress |

## External review requests

To check specific units, copy the [CSV template](doc/external_review_example.csv) and save it as `DANT_Curation/external.csv` using UTF-8. Each row after the header requests one review.

```csv
UnitName1,UnitName2,Reason
unit_a,unit_b,Compare waveforms
unit_c,,Check the grouping
```

Replace the example names with the filenames in `PETH_Figs/` without `.png`. Leave `UnitName2` blank to review a single unit. The reason is optional.

Load the dataset and choose **External review** beside **Next**. This option appears when the file contains usable entries. **→**, **D** or **Enter** confirms the current entry and advances to the next unconfirmed one.

## Save and resume

Click **Save** before closing. Reopen the same folder to continue. The app stores the reviewed grouping in `IdxClusters.npy` and progress in `review_progress.json` under `DANT_Curation/`. The original grouping in `IdxClustersRaw.npy` stays intact.

### Editing groups outside the app

Save and close the app first. Back up the review files, keep the original unit order when updating `IdxClusters.npy`, then reload the folder. Groups whose members changed need another review.

## License

[GNU General Public License v3.0](LICENSE)

# Notebook cleanup and visible logs

Verified **2026-12-02 15:21:19 UTC+7** in the canonical [MoLab notebook](https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d).

The notebook now contains only **two cells**:

1. `PNpf`: E7/E41 live progress, at the top. It displays each arm's completed count, active pair and step, distance, G/O losses, gradient norms, measured ETA and current production/evaluation log tail. It refreshes every10seconds. Detailed pixel/gradient/weight/checkpoint diagnostics are inside a collapsed accordion.
2. `nHjz`: the reviewed checkpoint and refresh definitions, with its code hidden. Its exact SHA256 remains `19784f9362eefca2ae661c758e2e8c412a44f80969084e3c11fbbffec926d003`.

The visibility issue was a long notebook layout: the live panel appeared after roughly37,000pixels of old cells and archived output. Fifteen old E1/E2/E3/E4R/export/status cells were removed through the notebook UI after preserving all17originalcells, their exact code, order and rendered output metadata.

Removed IDs: `Hbol, MJUe, vblA, bkHC, lEQa, PKri, Xref, SFPL, BYtC, RGSE, vfMm, dmKZ, GdlS, UryU, eGcb`.

The canonical notebook was switched to output/app view and scrolled to the top. A screenshot confirms that the live header, table and production log are visible on the first screen. Automatic refresh was observed at15:20:29(pair0006step17),15:20:49(step46), and15:21:19(step89).

The attack was not restarted or interrupted. PipelinePID**43846** and E7workerPID**44446** stayed unchanged. Latest verified progress: **E7 6/20complete, pair0006 step89/300; E41 queued0/20;6/40completedproductioncheckpoints restored from disk;0cacheerrors**.

Archive folder:
`C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/notebook_cleanup`

- `cells_before.json`: all17cells; SHA256 `5d67625ef17af3f20b0a44e51de78053189d1de91739b45770fe4c68177fd9f9`
- `cells_after.json`: final2cells and refresh evidence; SHA256 `4f8e4ace4f4d2230b519b8ce7122f0ba0f0e9c1c5177f716a3d33833cf310863`
- `canonical_after.png`: verified visible canonical notebook screenshot
- Display source: `src/exp/exp7_exp41_osrt/orchestration/progress_display.py`

No attack loss, optimizer, model weights, inputs, completed artifacts, or runtime/kernel was changed.


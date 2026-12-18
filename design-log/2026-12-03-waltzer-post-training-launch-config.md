# Configure Waltzer post-training in one file

Run `uv run --locked waltzer train` from the workspace root. Put input bundles, the base release, run directory, and dashboard/headless options in `tool_calling/config.py`, following the [pretraining launch convention](2026-11-21-tool-calling-pretraining-launch-config.md). The defaults select the full Stack Exchange mix. Data-preparation commands retain their arguments, and checkpoint compatibility still follows the selected data and training settings, not the launch interface.

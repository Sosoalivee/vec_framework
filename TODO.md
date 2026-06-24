# TODO

- [ ] Inspect current plotting script (`plot.py`) and identify which algorithms/Excel file it targets.
- [ ] Update `plot.py` to read `outputs/MADDPG_Comparison_Tasks_Seeds-2.xlsx` (not the baselines-only Excel).
- [ ] Extend plotting to include algorithms: `MADDPG`, `MAD4PG-RIS`, `NGTO`, `Random`, `FCFS`.
- [ ] Ensure bar offsets, colors, and ordering are consistent for 5 algorithms.
- [x] Run `python plot.py` to verify figures generate without errors.

- [ ] (Optional) Save/overwrite `Success_Rate.png`, `Avg_Delay.png`, `Avg_Energy.png` under `outputs/graphs/` if desired.

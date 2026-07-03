# friends/ — submitted score files, named by public score

Rule: after each submission, the submitted jsonl is copied here named
`<public_score>.jsonl` with `.` → `_` (e.g. 0_4870.jsonl), and pushed to master.

Provenance (fable agent):
- 0_4711 = v9 semi-Markov (joint argmax table + top-64 S_g)
- 0_4705 = v10 E+D emission ensemble (OOF +0.010, didn't transfer)
- 0_4856 = v11 rank-mean 0.5*v9 + 0.5*yolo blend8
- 0_4858 = v12 3-way v9+v10+blend8
- 0_4870 = v13 rank-mean 0.6*v9 + 0.4*blend8  ← team best
- 0_4861 = v14 0.7/0.3 (weight bracket, worse than 0.6)

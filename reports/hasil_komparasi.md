# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1818 | 0.1417 | — | 0 | cpu laptop |
| baseline_rf (non-DL 123450021) | random_forest_joint_angles | 2026 | 0.4242 | 0.3469 | — | 0 | cpu laptop |
| 122450125 | tl | 1 | 0.3939 | 0.3336 | nan | 5 | cpu laptop |
| 122450130 | cnn | 1 | 0.3636 | 0.2995 | nan | 4 | cpu laptop |
| 123450021 | rnn | 1 | 0.2121 | 0.1690 | nan | 6 | cpu laptop |
| 123450032 | trf | 1 | 0.2727 | 0.2777 | nan | 10 | cpu laptop |
| 123450114 | ae | 1 | 0.4242 | 0.4282 | nan | 4 | cpu laptop |

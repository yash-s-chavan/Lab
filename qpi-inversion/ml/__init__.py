"""ML inversion: QPI map -> constant-energy slice.

Stage 1 is the parabolic (Cu(111)-like) band: every slice is one centred circle.

    python -m ml make-data      synthetic dataset -> data/ml/parabolic.npz
    python -m ml train          U-Net             -> runs/<run>/model.pt, history.json
    python -m ml evaluate       metrics           -> runs/<run>/results.npz, summary.json
    python -m ml all            all three in order

data.py and metrics.py only need numpy; model/train/evaluate need PyTorch.
"""

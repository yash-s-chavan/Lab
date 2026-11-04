from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

# ---------------- original generator (unchanged physics) ----------------
base_grid = np.linspace(-9, 9, 161)
exact_kx = np.array([0.0, 2*np.pi/np.sqrt(3), -2*np.pi/np.sqrt(3), 0.85*np.pi, -0.85*np.pi, np.pi, -np.pi, 4*np.pi/np.sqrt(3), -4*np.pi/np.sqrt(3)])
exact_ky = np.array([0.0, 2*np.pi/3, -2*np.pi/3, 4*np.pi/3, -4*np.pi/3, 0.85*np.pi, -0.85*np.pi, np.pi, -np.pi, 2*np.pi, -2*np.pi, 8*np.pi/3, -8*np.pi/3])

kx_vals = np.unique(np.round(np.concatenate([base_grid, exact_kx]), 10))
ky_vals = np.unique(np.round(np.concatenate([base_grid, exact_ky]), 10))
KX, KY = np.meshgrid(kx_vals, ky_vals)

f_sq = np.maximum(0.0, 1.0 + 4.0*np.cos(np.sqrt(3)*KX/2.0)*np.cos(KY/2.0) + 4.0*(np.cos(KY/2.0)**2))
sq_disp = (1.0 - np.cos(KX)) + (1.0 - np.cos(KY))
k0 = 0.85*np.pi
si_valley = np.minimum((np.abs(KX) - k0)**2 + KY**2, KX**2 + (np.abs(KY) - k0)**2)

materials = {
    "Graphene": {"a_A": 2.46, "Eg": 0.00, "E_p": 2.7*np.sqrt(f_sq), "E_m": -2.7*np.sqrt(f_sq)},
    "h-BN":     {"a_A": 2.50, "Eg": 5.95, "E_p": np.sqrt((5.95/2)**2 + (2.3**2)*f_sq), "E_m": -np.sqrt((5.95/2)**2 + (2.3**2)*f_sq)},
    "MoS2_1L":  {"a_A": 3.16, "Eg": 1.80, "E_p": np.sqrt((1.80/2)**2 + (1.1**2)*f_sq), "E_m": -np.sqrt((1.80/2)**2 + (1.1**2)*f_sq)},
    "GaAs":     {"a_A": 5.65, "Eg": 1.42, "E_p": 0.71 + 2.0*sq_disp, "E_m": -0.71 - 0.7*sq_disp},
    "Silicon":  {"a_A": 5.43, "Eg": 1.12, "E_p": 0.56 + 1.72*np.sin(np.minimum(np.sqrt(si_valley), np.pi)/2)**2, "E_m": -0.56 - 1.08*sq_disp},
    "Cu_Metal": {"a_A": 3.61, "Eg": 0.00, "E_p": -2.0*(np.cos(KX) + np.cos(KY)), "E_m": np.zeros_like(KX)},
}

# ---------------- 1) original CSV ----------------
rows = []
for name, m in materials.items():
    rows.append(pd.DataFrame({
        "material": name,
        "kx_norm": KX.ravel(), "ky_norm": KY.ravel(),
        "kx_inv_A": KX.ravel()/m["a_A"], "ky_inv_A": KY.ravel()/m["a_A"],
        "E_conduction_eV": m["E_p"].ravel(), "E_valence_eV": m["E_m"].ravel(),
        "bandgap_eV": m["Eg"],
    }))
full = pd.concat(rows, ignore_index=True)
full.to_csv(DATA/"band_structures_3d_full_bz.csv", index=False)

# ---------------- 2) grid NPZ (shape = (n_ky, n_kx)) ----------------
names = list(materials)
npz = {
    "materials": np.array(names),
    "kx": kx_vals, "ky": ky_vals,
    "a_A": np.array([materials[n]["a_A"] for n in names]),
    "Eg": np.array([materials[n]["Eg"] for n in names]),
    "E_cond": np.stack([materials[n]["E_p"] for n in names]),   # (n_mat, n_ky, n_kx)
    "E_val":  np.stack([materials[n]["E_m"] for n in names]),
    # Cu has no real valence band in this model: flag it
    "has_valence": np.array([n != "Cu_Metal" for n in names]),
}
np.savez_compressed(DATA/"band_structures.npz", **npz)

print("CSV rows:", len(full))
print("Grid shape per material:", KX.shape)

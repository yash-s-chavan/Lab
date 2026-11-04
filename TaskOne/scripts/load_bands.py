from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def load_bands(path=DATA/"band_structures.npz"):
    d = np.load(path)
    out = {}
    for i, name in enumerate(d["materials"]):
        out[str(name)] = {
            "kx": d["kx"], "ky": d["ky"],
            "E_cond": d["E_cond"][i], "E_val": d["E_val"][i],
            "a_A": float(d["a_A"][i]), "Eg": float(d["Eg"][i]),
            "has_valence": bool(d["has_valence"][i]),
        }
    return out


if __name__ == "__main__":
    for name, m in load_bands().items():
        ec, ev = m["E_cond"], m["E_val"]
        line = f"{name:9s} a={m['a_A']:.2f}A  Eg(param)={m['Eg']:.2f}  E_cond[{ec.min():6.2f},{ec.max():6.2f}]"
        if m["has_valence"]:
            line += f"  E_val[{ev.min():6.2f},{ev.max():6.2f}]  gap(grid)={ec.min()-ev.max():.3f}"
        print(line)

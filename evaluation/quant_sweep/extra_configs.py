"""Follow-up configurations: per-channel weights combined with keeping L1 wide or with narrower activations."""
import json, pickle
import numpy as np
import quant_sweep as q

d = pickle.load(open(q.CACHE, "rb"))
full = [q.AF] * len(q.STAGES)
maxima = [0] * len(q.STAGES)
for g in d["calib"]:
    q.run(g, q.to_int(d["layers"]), full, 16, record=maxima)
base, _ = q.evaluate(d["test"], q.to_int(d["layers"]), full, 16, d["mean"], d["scale"])
configs = [("W8A16 chan, L1 kept 16-bit", 8, "chan", 16, [1, 2, 3, 4, 5]),
           ("W8A16 chan, only L2+L3 at 8-bit", 8, "chan", 16, [1, 2]),
           ("W8A16 pow2, only L2+L3 at 8-bit", 8, "pow2", 16, [1, 2]),
           ("W8A12 chan", 8, "chan", 12, None),
           ("W8A8 chan", 8, "chan", 8, None),
           ("W6A16 chan, L1 kept 16-bit", 6, "chan", 16, [1, 2, 3, 4, 5])]
out = []
for name, wb, scheme, ab, only in configs:
    layers = q.to_int(q.quantize_weights(d["layers"], wb, scheme, only))
    pred, m = q.evaluate(d["test"], layers, q.act_fracs_for(ab, maxima), ab, d["mean"], d["scale"])
    m["max_abs_diff_vs_W16A16"] = float(np.abs(pred - base).max())
    out.append({"name": name, **m})
    print(f"{name:<40} MAE {m['mae']:.6f}  RMSE {m['rmse']:.6f}  r {m['pearson_r']:.4f}  sat {m['saturated_values']}", flush=True)
json.dump(out, open(q.OUT / "extra_results.json", "w"), indent=2)

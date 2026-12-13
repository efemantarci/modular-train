import sys; sys.path.insert(0, '/home/user/modular-train/multi-tx/analysis')
import numpy as np, time
from crb_mixture import Bank, precompute
from mle import fit, sample_scene, score
from counterexample import rotate
S = '/tmp/claude-0/s/253625985895/scratchpad'
bank = Bank(precompute(f'{S}/density_bank.npz')); rng = np.random.default_rng(11)
a = np.array([0., 0., 1.])
for d1, d2, s in [(8, 12, 1.0), (9, 11, 1.0), (6, 14, 0.5)]:
    T = np.array([d1 * a, d2 * rotate(a, s)]); errs = []; t0 = time.time()
    for _ in range(int(sys.argv[1])):
        u, b = sample_scene(bank, T, rng)
        est, _ = fit(bank, u, b)
        m, ang, _ = score(est, T); errs.append(np.mean(m))
    errs = np.array(errs)
    print(f'{d1}&{d2} um, {s} deg: MLE mean MAPE {errs.mean():.2f} ± {errs.std()/np.sqrt(len(errs)):.2f}  median {np.median(errs):.2f}  max {errs.max():.1f}  ({time.time()-t0:.0f}s)', flush=True)

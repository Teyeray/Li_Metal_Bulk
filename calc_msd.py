import os
import glob
import json
import MDAnalysis as mda
import MDAnalysis.transformations as trans
from MDAnalysis.analysis import msd
import numpy as np
from scipy.stats import linregress
import warnings

warnings.filterwarnings('ignore')

results = {}

for run_dir in sorted(glob.glob('run_*')):
    config_path = os.path.join(run_dir, 'config.json')
    if not os.path.exists(config_path): continue
    
    gro_path = os.path.join(run_dir, 'params/solvent_salt.gro')
    nvt_dcd = os.path.join(run_dir, 'transport_results/nvt.dcd')
    npt_dcd = os.path.join(run_dir, 'transport_results/npt.dcd')
    
    dcd_to_use = None
    if os.path.exists(nvt_dcd):
        try:
            mda.Universe(gro_path, nvt_dcd)
            dcd_to_use = nvt_dcd
        except: pass
    if not dcd_to_use and os.path.exists(npt_dcd):
        try:
            mda.Universe(gro_path, npt_dcd)
            dcd_to_use = npt_dcd
        except: pass
        
    if not dcd_to_use: continue
    
    try:
        u = mda.Universe(gro_path, dcd_to_use)
        
        # No unwrapping as it fails without bond info.
        cation = u.select_atoms("resname LI or resname Li or resname LIT")
        anions = u.select_atoms("resname FSI or resname PF6 or resname BF4 or resname TFSI")
        
        if len(cation) == 0 or len(anions) == 0:
            print(f"{run_dir}: No cations or anions found.")
            continue
            
        # NVT has 20000 frames, NPT 8000 frames. Use stride to get ~500 frames for speed.
        stride = max(1, len(u.trajectory) // 500)
        dt_ps = 1.0 * stride # Output frequency is 1 ps/frame
        
        msd_cat = msd.EinsteinMSD(cation, msd_type='xyz', fft=True)
        msd_cat.run(step=stride)
        
        msd_an = msd.EinsteinMSD(anions, msd_type='xyz', fft=True)
        msd_an.run(step=stride)
        
        n_points = len(msd_cat.results.timeseries)
        start_fit = int(n_points * 0.4) # fit from 40% to 100%
        
        time_array = np.arange(n_points) * dt_ps # time in ps
        
        slope_cat, _, _, _, _ = linregress(time_array[start_fit:], msd_cat.results.timeseries[start_fit:])
        D_cat = max(0, slope_cat / 6.0 * 1e-4) # cm^2/s
        
        slope_an, _, _, _, _ = linregress(time_array[start_fit:], msd_an.results.timeseries[start_fit:])
        D_an = max(0, slope_an / 6.0 * 1e-4) # cm^2/s
        
        t_li = D_cat / (D_cat + D_an) if (D_cat + D_an) > 0 else 0
        
        results[run_dir] = {
            "D_Li": D_cat,
            "D_anion": D_an,
            "t_Li": t_li
        }
        print(f"{run_dir}: D_Li={D_cat:.2e}, D_an={D_an:.2e}, t_Li={t_li:.3f}")
        
    except Exception as e:
        print(f"Error on {run_dir}: {e}")

with open('msd_results.json', 'w') as f:
    json.dump(results, f, indent=4)

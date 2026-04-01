import os
import json
import pandas as pd
import glob
import numpy as np

results = []

for run_dir in sorted(glob.glob('run_*')):
    config_path = os.path.join(run_dir, 'config.json')
    if not os.path.exists(config_path):
        continue
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    npt_path = os.path.join(run_dir, 'transport_results/npt_state.csv')
    if os.path.exists(npt_path):
        try:
            # Read the CSV file. The first line has #"Step", so we need to handle it.
            df = pd.read_csv(npt_path)
            # Clean column names: remove # and quotes
            df.columns = [c.lstrip('#').strip('"') for c in df.columns]
            
            # Assuming record every 1 ps, last 1000 lines is last 1000 ps
            last_1000 = df.tail(1000)
            avg_density = last_1000['Density (g/mL)'].mean()
            avg_temp = last_1000['Temperature (K)'].mean()
        except Exception as e:
            print(f"Error reading {npt_path}: {e}")
            avg_density = np.nan
            avg_temp = np.nan
    else:
        avg_density = np.nan
        avg_temp = np.nan
        
    results.append({
        'Run': run_dir,
        'Components': str(config.get('components', {})),
        'Density (g/mL)': avg_density,
        'Temp (K)': avg_temp
    })

res_df = pd.DataFrame(results)
res_df.to_csv('summary_results.csv', index=False)
print(res_df.to_markdown(index=False))

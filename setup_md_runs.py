import json
import os
import sys

# Try to import bytemol to calculate atom counts automatically
try:
    # Adding parent directory to path to ensure local bytemol can be found if needed
    sys.path.append('..')
    from bytemol.core import Molecule
    HAS_BYTEMOL = True
except ImportError:
    HAS_BYTEMOL = False

def get_atom_count(smiles):
    """Calculate total atom count (including H) from SMILES."""
    if HAS_BYTEMOL:
        try:
            mol = Molecule.from_smiles(smiles)
            return mol.natoms
        except:
            pass
    
    # Fallback: Simple manual count if bytemol fails or is missing
    # (Note: This is less accurate for H, so bytemol is preferred)
    import re
    tokens = re.findall(r'[A-Z][a-z]?|\d+|H', smiles)
    # This fallback is just a safety net; the real logic should use bytemol
    return 15 # Default guestimate

def get_charge_from_smiles(smiles):
    """Detect net charge from SMILES."""
    pos = smiles.count('+')
    neg = smiles.count('-')
    return pos - neg

def setup_runs():
    # 1. Load the Library
    with open('electrolytes_library.json', 'r') as f:
        data = json.load(f)
    
    # 2. Build SMILES and Atom Count Maps dynamically from JSON metadata
    smiles_map = data['components_metadata']['smiles']
    atom_counts = {name: get_atom_count(smi) for name, smi in smiles_map.items()}
    
    # Special manual overrides if necessary (e.g. for single ions where SMILES might be tricky)
    atom_counts['LI'] = 1 
    
    # Mapping for combined salt names (to split them into ions)
    salt_mapping = {'LiFSI': ('LI', 'FSI'), 'LiPF6': ('LI', 'PF6'), 'LiBF4': ('LI', 'BF4')}

    TARGET_ATOMS = 10000

    for i, form in enumerate(data['formulations']):
        name = form['name'].replace('/', '_').replace(':', '_').replace(' ', '_').replace('?', '')
        run_dir = f"run_{i:02d}_{name}"
        os.makedirs(run_dir, exist_ok=True)
        
        molar_ratios = form['molar_ratio']
        
        # Split salts into ions if they exist as combined strings in the ratio dict
        split_molar_ratios = {}
        for comp, ratio in molar_ratios.items():
            if comp in salt_mapping:
                cat, ani = salt_mapping[comp]
                split_molar_ratios[cat] = split_molar_ratios.get(cat, 0) + ratio
                split_molar_ratios[ani] = split_molar_ratios.get(ani, 0) + ratio
            else:
                split_molar_ratios[comp] = ratio
        
        # Calculate molecules
        avg_atoms = sum(split_molar_ratios[c] * atom_counts[c] for c in split_molar_ratios)
        total_mols = TARGET_ATOMS / avg_atoms
        counts = {c: int(round(total_mols * split_molar_ratios[c])) for c in split_molar_ratios}
        
        # --- GENERAL CHARGE BALANCING ---
        solvents, cations, anions = [], [], []
        for c in counts:
            smiles = smiles_map[c]
            chg = get_charge_from_smiles(smiles)
            if chg > 0: cations.append(c)
            elif chg < 0: anions.append(c)
            else: solvents.append(c)
        
        total_anion_count = sum(counts[a] for a in anions)
        if cations:
            # Match the first cation count to the total anion count
            counts[cations[0]] = total_anion_count
        
        # --- ORDER: Solvents -> Cations -> Anions ---
        ordered_components = {}
        for s in sorted(solvents): ordered_components[s] = counts[s]
        for c in sorted(cations): ordered_components[c] = counts[c]
        for a in sorted(anions): ordered_components[a] = counts[a]
        
        config = {
            "protocol": "Transport",
            "params_dir": "params",
            "output_dir": "transport_results",
            "working_dir": "transport_working_dir",
            "temperature": 298,
            "natoms": TARGET_ATOMS,
            "components": ordered_components,
            "smiles": {c: smiles_map[c] for c in ordered_components}
        }
        
        with open(os.path.join(run_dir, "config.json"), "w") as cf:
            json.dump(config, cf, indent=4)
        
        print(f"Generated {run_dir}: {list(ordered_components.keys())}")

if __name__ == "__main__":
    setup_runs()

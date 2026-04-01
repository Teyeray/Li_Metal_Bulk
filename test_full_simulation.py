import os
import sys
import openmm
import openmm.app as app
import openmm.unit as unit
from velocityverletplugin import VVIntegrator

# Set LD_LIBRARY_PATH
os.environ["LD_LIBRARY_PATH"] = "/home/jmchen/miniconda3/envs/bff/openmm/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

def test_full():
    try:
        print("Creating harmonic oscillator system...")
        system = openmm.System()
        system.addParticle(39.948 * unit.amu) # Argon
        system.addParticle(39.948 * unit.amu)
        
        force = openmm.HarmonicBondForce()
        # r0 = 0.4 nm, k = 1000 kJ/mol/nm^2
        force.addBond(0, 1, 0.4*unit.nanometer, 1000*unit.kilojoule_per_mole/unit.nanometer**2)
        system.addForce(force)
        
        # VVIntegrator parameters
        temp = 300*unit.kelvin
        freq = 1.0/unit.picosecond
        dt = 0.002*unit.picosecond
        integrator = VVIntegrator(temp, freq, temp, freq, dt, 1, 1)
        
        platform = openmm.Platform.getPlatformByName('CUDA')
        context = openmm.Context(system, integrator, platform)
        
        # Initial state: stretched bond (0.5 nm instead of 0.4 nm)
        positions = unit.Quantity([(0,0,0), (0.5,0,0)], unit.nanometer)
        context.setPositions(positions)
        context.setVelocitiesToTemperature(temp)
        
        state0 = context.getState(getEnergy=True)
        e0 = state0.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        print(f"Initial Potential Energy: {e0:.4f} kJ/mol")
        # Expected: 0.5 * k * (r-r0)^2 = 0.5 * 1000 * (0.1)^2 = 5.0 kJ/mol
        
        print("Running 100 steps...")
        integrator.step(100)
        
        state1 = context.getState(getEnergy=True, getPositions=True)
        e1 = state1.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        print(f"Final Potential Energy: {e1:.4f} kJ/mol")
        print(f"Final Positions:\n{state1.getPositions()}")
        
        print("Full test PASSED")
    except Exception as e:
        print(f"Full test FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_full()

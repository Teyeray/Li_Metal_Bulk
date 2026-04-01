import os
import sys

# Try to fix the LD_LIBRARY_PATH dynamically
bff_lib = "/home/jmchen/miniconda3/envs/bff/lib"
if bff_lib not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = bff_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")

try:
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    print("OpenMM version:", openmm.__version__)
except Exception as e:
    print(f"Failed to import OpenMM: {e}")
    sys.exit(1)

try:
    # We know it fails on 'import openmm.openmm' inside velocityverletplugin
    # Let's try to bypass or handle it
    import velocityverletplugin
    from velocityverletplugin import VVIntegrator
    print("Successfully imported VVIntegrator from velocityverletplugin")
except Exception as e:
    print(f"Failed to import velocityverletplugin: {e}")
    # If it failed due to the RPMD symbol, we might be in trouble
    # but let's see if we can at least see what's in it
    try:
        import _velocityverletplugin
        print("Low-level _velocityverletplugin imported")
    except Exception as e2:
        print(f"Low-level _velocityverletplugin import failed: {e2}")

def test_simulation():
    try:
        # Create a very simple system: 2 argon atoms
        system = openmm.System()
        system.addParticle(39.948 * unit.amu)
        system.addParticle(39.948 * unit.amu)
        
        # Add a simple harmonic bond just to have some force
        force = openmm.HarmonicBondForce()
        force.addBond(0, 1, 0.4*unit.nanometer, 1000*unit.kilojoule_per_mole/unit.nanometer**2)
        system.addForce(force)
        
        # Use VVIntegrator with 7 parameters
        temperature = 300 * unit.kelvin
        frequency = 1 / unit.picosecond
        drudeTemperature = 300 * unit.kelvin
        drudeFrequency = 1 / unit.picosecond
        stepSize = 0.001 * unit.picosecond
        numNHChains = 1
        loopsPerStep = 1
        
        integrator = VVIntegrator(temperature, frequency, drudeTemperature, drudeFrequency, stepSize, numNHChains, loopsPerStep)
        print("VVIntegrator created successfully")
        
        # Check if it has some expected methods for nonequ
        # Usually these have methods to set velocity or similar
        print("VVIntegrator methods:", [m for m in dir(integrator) if not m.startswith('_')])
        
        platform = openmm.Platform.getPlatformByName('Reference')
        context = openmm.Context(system, integrator, platform)
        
        # Set initial positions
        positions = unit.Quantity([(0,0,0), (0.4,0,0)], unit.nanometer)
        context.setPositions(positions)
        context.setVelocitiesToTemperature(temperature)
        
        print("Initial energy:", context.getState(getEnergy=True).getPotentialEnergy())
        integrator.step(10)
        print("Energy after 10 steps:", context.getState(getEnergy=True).getPotentialEnergy())
        print("Simulation test PASSED")
        
    except Exception as e:
        print(f"Simulation test FAILED: {e}")
        import traceback
        traceback.print_exc()

if 'VVIntegrator' in globals():
    test_simulation()

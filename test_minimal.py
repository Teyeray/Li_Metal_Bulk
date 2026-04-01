import os
import sys

# Set LD_LIBRARY_PATH before anything else
os.environ["LD_LIBRARY_PATH"] = "/home/jmchen/miniconda3/envs/bff/openmm/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

try:
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from velocityverletplugin import VVIntegrator
    print("Imports successful")
except Exception as e:
    print(f"Import failed: {e}")
    sys.exit(1)

def test_minimal():
    try:
        print("Creating system...")
        system = openmm.System()
        system.addParticle(1.0 * unit.amu)
        
        print("Creating integrator...")
        integrator = VVIntegrator(300*unit.kelvin, 1.0/unit.picosecond, 300*unit.kelvin, 1.0/unit.picosecond, 0.001*unit.picosecond, 1, 1)
        
        print("Getting platform...")
        platform = openmm.Platform.getPlatformByName('CUDA')
        
        print("Creating context...")
        # Often segfaults happen here if integrator/system are incompatible
        context = openmm.Context(system, integrator, platform)
        
        print("Setting positions...")
        context.setPositions([openmm.Vec3(0,0,0)]*unit.nanometer)
        
        print("Stepping...")
        integrator.step(1)
        
        print("Minimal test PASSED")
    except Exception as e:
        print(f"Minimal test FAILED: {e}")

if __name__ == "__main__":
    test_minimal()

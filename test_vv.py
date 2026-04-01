try:
    import openmm
    print("OpenMM imported successfully")
except Exception as e:
    print(f"OpenMM import failed: {e}")

try:
    import velocityverletplugin
    print("velocityverletplugin imported successfully")
    print("Members in velocityverletplugin:", [m for m in dir(velocityverletplugin) if 'Verlet' in m])
except Exception as e:
    print(f"velocityverletplugin import failed: {e}")
    # Try to see where it is failing
    import traceback
    traceback.print_exc()

"""V7.1 trajectory acquisition launcher."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from curriculum.run_curriculum_v71 import main
if __name__=='__main__':
    main()

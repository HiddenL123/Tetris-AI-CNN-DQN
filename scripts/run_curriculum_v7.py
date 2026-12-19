"""V7 autonomous tactical curriculum launcher."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from curriculum.run_curriculum_v7 import main
if __name__=='__main__':
    main()

"""V1 DQN launcher."""
if __package__ in (None,''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rl.run_mcts_v1 import main
if __name__=='__main__':main()

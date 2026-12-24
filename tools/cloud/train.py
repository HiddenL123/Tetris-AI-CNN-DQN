"""Cloud-only wrapper: environment checks, then the unmodified PBT CLI protocol."""
def main():
    import platform
    import subprocess
    import sys
    import torch
    if platform.system()!='Linux':raise RuntimeError('Cloud training wrapper requires Linux')
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable')
    if torch.__version__.split('+')[0]!='2.9.1':raise RuntimeError('Expected PyTorch 2.9.1')
    # Windows DLLs are deliberately not transported. Build ABI 9 from the packaged source.
    subprocess.run([sys.executable,'-B','-m','tools.build.build_native_search','--compiler','g++'],check=True)
    from curriculum.distillation.run_dynamic_policy import engine
    engine()
    from rl.pbt.run_az_ranked_pbt import main as train
    train()


if __name__=='__main__':main()

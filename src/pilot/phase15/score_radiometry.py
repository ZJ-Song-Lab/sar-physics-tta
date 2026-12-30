"""Use the frozen scorer in a separate output directory."""
if __name__=='__main__':
    import os
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import scores,shared
    scores.BASE=shared.RUN=shared.BASE/'radiometry'
    scores.main()


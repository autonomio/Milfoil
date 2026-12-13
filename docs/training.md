# Training costs and measurements

The `ml-training` catalog covers transformer matrix work, training FLOPs, energy, elapsed time, token throughput, mean loss, accuracy and a fitted loss scaling law. Each record gives the source, units and assumptions.

```sh
solvergen equations ml-training/training-energy --dimensions --check examples/equations/ml-training-energy.json
solvergen equations ml-training/block-attention-macs --check examples/equations/ml-block-attention.json
solvergen equations ml-training/scaling-loss --check examples/equations/ml-scaling-loss.json
```

Compare `causal-attention-macs` and `block-attention-macs` at the same context length. Add `shared-macs` to each before comparing total matrix work. Energy requires average power and elapsed time over the same measurement boundary. Compare loss and accuracy on identical targets. The scaling example checks the arithmetic of [Hoffmann et al., equation (10)](https://arxiv.org/pdf/2203.15556v1#page=25) using bounded inverse powers. Its interval excludes uncertainty in the fit and transfer to another architecture.

## CPU and GPU training observations

```sh
solvergen training --device cpu --check
solvergen training --device gpu --check
```

Omit `--device` for both. The packaged M1 Max measurements pair dense causal attention with local attention plus one summary per 128-token block in the second layer. Each device covers three widths (64, 128, 256) and three seeds. Each pair uses the same initial weights, 192 updates of 2,048 characters and 110,592 held-out next-character targets. Divide `nll_micronats` by one million and the target count for mean loss, and `correct` by the target count for accuracy.

`--check` asks Z3 whether the sparse model strictly improves each metric for every weighting of the paired seeds at each device and width. Energy sums system-wide CPU, GPU and DRAM counters during training, including concurrent activity. The two-second background samples are shown separately. Timing and energy exclude warm-up and scoring. These observations cannot establish isolated job energy or predict larger models.

The GPU output also includes [EfficientLLM, Table 3](https://arxiv.org/pdf/2505.13840v1#page=41), with NVIDIA GH200 measurements from 0.5B to 3B parameters. This table reports power, step time and perplexity for different attention variants. It lacks matching controls for the four checks.

To collect fresh pairs on Apple silicon, install `torch` and `zeus-apple-silicon` separately. Use the original [Tiny Shakespeare input](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). The script checks its digest.

```sh
OMP_WAIT_POLICY=PASSIVE VECLIB_MAXIMUM_THREADS=6 PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/measure_ml_training.py input.txt > pairs.json
```

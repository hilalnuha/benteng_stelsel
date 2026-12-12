# Benteng Stelsel Cryptanalysis (BSC) and Benteng Stelsel Optimizer (BSO)

Code for the paper *The Benteng Stelsel Strategy in the Cryptanalysis of Vigenere Encryption*, presented at the 2026 IEEE Asia Pacific Conference on Wireless and Mobile (APWiMob).

The paper proposes two algorithms inspired by the Benteng Stelsel (fortress-network) strategy of the Java War:
- **BSC (Benteng Stelsel Cryptanalysis)**: a two-stage attack on the Vigenere cipher. Stage 1 detects the key length with Kasiski voting and the index of coincidence, and Stage 2 recovers each key column by chi-square frequency analysis.
- **BSO (Benteng Stelsel Optimizer)**: the continuous-optimization counterpart of BSC. The best solutions act as fortresses, and the number of fortresses and the patrol radius shrink as the evaluation budget is consumed. Each soldier moves by encirclement, column-wise siege, or fortress-network maneuvers.

## Files
- `stelsel_bench.py`: benchmarks BSO against PSO, GA, and DE on ten standard test functions (Sphere, Schwefel 2.22, Schwefel 1.2, Rosenbrock, Step, Zakharov, Rastrigin, Ackley, Griewank, Schwefel 2.26) with the same population size and evaluation budget.

## Usage
```bash
python stelsel_bench.py                                  # 30 runs, D=30, 30000 evaluations
python stelsel_bench.py --runs 10 --dim 10 --evals 20000
python stelsel_bench.py --funcs F1 F5 F9
```
Results (summary tables, Wilcoxon tests, LaTeX table, convergence and box plots) are saved in `results/`.

## Citation
If you use this code, please cite:

> A. Ridho, G. M. Firdaus, H. H. Nuha, and F. Dawani, "The Benteng Stelsel Strategy in the Cryptanalysis of Vigenere Encryption," in *Proc. 2026 IEEE Asia Pacific Conference on Wireless and Mobile (APWiMob)*, 2026.

```bibtex
@inproceedings{ridho2026benteng,
  title     = {The Benteng Stelsel Strategy in the Cryptanalysis of Vigenere Encryption},
  author    = {Ridho, Abdurrahman and Firdaus, Gian Maxmillian and Nuha, Hilal H. and Dawani, Febri},
  booktitle = {2026 IEEE Asia Pacific Conference on Wireless and Mobile (APWiMob)},
  year      = {2026}
}
```

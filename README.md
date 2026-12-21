# Reaction-Diffusion Attention (RDA)
<!-- ---
This repository contains the original code used for the reproducible experiments presented in the paper **"Reaction-Diffusion Attention"**.

> **Note:** This repository is no longer actively maintained and has been **deprecated**. The NAC implementation has been moved to dedicated, actively maintained libraries for both TensorFlow and PyTorch.

## TensorFlow

- **GitHub:** https://github.com/itxwaleedrazzaq/keras-nac
- **PyPI:** https://pypi.org/project/keras-nac/

## PyTorch

- **GitHub:** https://github.com/itxwaleedrazzaq/torch-nac
- **PyPI:** https://pypi.org/project/torch-nac/

--- -->

## Experiments


### 1. Irregular Time-series

Training and evaluation on the irregular datasets.

```bash
python mnist_kfold.py
python spiral_kfold.py
python PhysioNet_kfold.py
```

---

### 3. Autonomous Vehicle (AVs) 

Training and evaluation on AVs environments.


```bash
python CarRacing_kfold.py
python udacity_kfold.py
```

---


---

### 3. Remaining Useful Life (RUL) Estimation

Code for RUL estimation experiments.

* Code and data available in: `RUL_exp/`

```bash
# Example: how to run
python rul_pcm_kfold.py
```

### 4. Long-Range Modeling (LRM)
Code for NAC LRD experiments.

```bash
python ETTm1_kfold.py
python weather_kfold.py
```


### 5. Run Time Experiment
Code for RDA run time experiment.

* Code and data available in: `RunTime_exp/`
```bash
# Example: how to run
python runtime.py
```

### 10. Misc
Contains miscellaneous codes:
* Example 1: Measuring Cell State: _cell_state.ipynb_
* Example 2: Measuring Bayesian Optimization Sample: _BayesianOptimization.py_

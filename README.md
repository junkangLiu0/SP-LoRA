# SPLoRA: Stable/Plastic LoRA Continual Learning

This standalone package contains SPLoRA organized in the learner → network → attention layout used by [LoDA](https://github.com/HHHLF/LoDA_ICML2026). SPLoRA uses one LoRA adapter per task and divides its rank dimensions into stable and plastic subspaces.

## Method

The implementation accumulates uncentered feature second moments:

$$
C_t=\mathbb E[x_tx_t^\top],\qquad H_{t-1}=\sum_{k<t}C_k.
$$

The stable basis is selected from the joint covariance:

$$
Q_S=\operatorname{TopEig}_{r_S}(H_{t-1}+C_t).
$$

For later tasks, the plastic basis uses a Cholesky-whitened current covariance:

$$
H_{t-1}+\varepsilon I=LL^\top,
$$

$$
Q_P=\operatorname{orth}\left[(I-Q_SQ_S^\top)L^{-\top}\operatorname{TopEig}_{r_P}(L^{-1}C_tL^{-\top})\right].
$$

The adapter is initialized with $A=[Q_S^\top;Q_P^\top]/\sqrt{3}$ and zero $B$, so the initial output perturbation is zero. Stable columns are merged with an energy-aware coefficient; plastic columns are merged directly.

SPLoRA builds on the covariance-aware stable/plastic protocol used by dLoRA, but replaces dLoRA's two independent adapters with one rank-partitioned adapter, adds adaptive stable-rank selection, and applies column-wise energy-aware merging. Cite upstream work and check its license when publishing derived code.

## Dataset preparation

Set `data_path` in a configuration under [exps/splora](./exps/splora/). CIFAR-100 downloads automatically when needed. Follow [PILOT](https://github.com/sun-hailong/LAMDA-PILOT) for ImageNet-A, ImageNet-R, and CUB-200.

## Environment

```bash
conda create -n splora python=3.10 -y
conda activate splora
pip install -r requirements.txt
```

The default network uses a pretrained ViT-B/16 checkpoint.

## Train

```bash
python main.py --config ./exps/splora/imga20.json --device 0
python main.py --config ./exps/splora/imgr20.json --device 0
python main.py --config ./exps/splora/cifar100.json --device 0
```

Useful overrides:

```bash
python main.py --config ./exps/splora/imga20.json --rank 64 --s_rank 32 --adaptive_srank 0
python main.py --config ./exps/splora/imga20.json --adaptive_srank 1 --tau_e 0.7
python main.py --config ./exps/splora/imga20.json --use_gao true
```

`rank` is the total adapter rank. `s_rank` is the stable rank when `adaptive_srank=0`; the plastic rank is `rank-s_rank`. `use_visual_prototypes` affects classifier inference and is independent of subspace initialization.

## Code structure

| Path | Responsibility |
| --- | --- |
| [methods/splora.py](./methods/splora.py) | Incremental training, GAO option, evaluation, and task lifecycle |
| [models/network_splora.py](./models/network_splora.py) | ViT wrapper and task classifiers |
| [models/decomposed_splora.py](./models/decomposed_splora.py) | Stable/plastic initialization, one-adapter forward path, and merge |
| [models/functions.py](./models/functions.py) | Mixup and CutMix helpers |
| [exps/splora](./exps/splora/) | Dataset and task configurations |
| [docs/splora.md](./docs/splora.md) | Implementation notes |

## Validation

```bash
python -m py_compile main.py trainer.py methods/splora.py models/network_splora.py models/decomposed_splora.py
python main.py --help
python -m unittest discover -s tests -p 'test_splora_subspace.py'
```

All three existing SPLoRA CPU tests pass, covering mapped plastic initialization, scaled orthogonality, and consistent forward/merge scaling. Standalone learner/network imports and configuration overrides were also checked. Full ImageNet-A training was not run for this packaging change and requires the dataset and pretrained checkpoint.

## Citation and acknowledgements

This package is a local SPLoRA variant, not the official LoDA release. Its learner, network and attention implementations are copied from the SPLoRA paths in the supplied research workspace. The standalone entry point and registration are adapted from that workspace's mLoRA export. The code shares the dLoRA stable/plastic and energy-aware merge framework; a single-module representation alone is not a new mathematical contribution when the factors, ranks and updates are matched.

For the LoDA reference repository:

```bibtex
@inproceedings{he2026task,
  title={Task-Driven Subspace Decomposition for Knowledge Sharing and Isolation in LoRA-based Continual Learning},
  author={Lingfeng He and De Cheng and Huaijie Wang and Xi Yang and Nannan Wang and Xinbo Gao},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026}
}
```

We acknowledge [LoDA](https://github.com/HHHLF/LoDA_ICML2026), [PILOT](https://github.com/sun-hailong/LAMDA-PILOT), and the dLoRA implementation in the source workspace. No new license or publication claim is assigned to this export. Dataset files, pretrained weights, experimental logs and checkpoints are not included.

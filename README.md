# Environment-Aware Channel Inference via Cross-Modal Flow: From Multimodal Sensing to Wireless Channels #
Guangming Liang, Mingjie Yang, Dongzhu Liu, Paul Henderson, and Lajos Hanzo  
[IEEE Transactions on Mobile Computing, vol. 25, no. 11, pp. 20965-20981, 2026](https://doi.org/10.1109/TMC.2026.3717110) | [arXiv](https://arxiv.org/abs/2512.04966) | [BibTeX](references.bib)

> [!IMPORTANT]
> This code is adapted to the public [Multimodal-Wireless (MMW) dataset](https://le-liang.github.io/mmw/).
> The paper used a separate custom dataset generated with Blender and Sionna.
> This release does not include that dataset or its generator. Results on MMW should be reported separately from the paper's numerical results.

The model estimates complex MIMO channel state information (CSI) from an RGB image, a LiDAR point cloud and the target vehicle’s XY coordinates without receiving pilot observations. An attention-based encoder produces a channel prior. A time-conditioned U-Net learns a velocity field that refines the prior into a CSI estimate.

## Quick start without a dataset

Run the following in a Python 3.10 environment. For GPU training, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. The scripts select CUDA when available and otherwise use the CPU.

~~~bash
git clone https://github.com/GM-Leung/Environment-Aware-Channel-Inference.git
cd Environment-Aware-Channel-Inference
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

The test creates ten temporary frames with two vehicles each and small synthetic channels. It runs joint training with both single and dual sensor views, reloads checkpoints, then checks held-out frame IDs and prediction files. It requires no downloads after installation. A passing test ends with **OK**. This checks the pipeline only. No trained weights or MMW benchmark scores are distributed.

## Train on Multimodal-Wireless

1. Obtain matching sunny Town03 T-junction sensor and V2I channel files from the [dataset project](https://le-liang.github.io/mmw/).
2. Follow the [data layout and preprocessing guide](DATA.md). The default root is `data/Multimodal-Wireless` and contains `sunny/`. Training and inference automatically detect single or repeated scenario and town folders.
3. From the repository root, run a short joint training job and evaluate its best checkpoint.

~~~bash
python train.py --data_root data/Multimodal-Wireless --epochs 1 --batch_size 4 --output_dir outputs/demo
python infer.py --checkpoint_dir outputs/demo --split test --n_steps 7 --sample_num 8 --save predictions.npz
~~~

The short run checks installation and file alignment. For a longer run, choose a fresh output directory and increase the training budget. Use `python train.py --help` and `python infer.py --help` for additional options.

| Setting | Default | Effect |
| --- | --- | --- |
| Sensor actor | `rsu_1` | Roadside sensors and target vehicle position. Use `same` for vehicle sensors or `both` for both views. |
| Joint objective | End-to-end | Squared Frobenius velocity error plus one-way contrastive alignment and a KL penalty. |
| Input | 128 x 128 RGB, 1,024 points | Only the target XY coordinates enter the GPS encoder. |
| Training | 2,000 epochs, batch 128 | Adam at 0.0001, no weight decay. Stop after 50 epochs without validation improvement. |
| CSI scaling | `--normalize_channel true` | Each nonzero channel matrix has unit average power per complex entry. |
| Inference | `--solver ab2 --n_steps 7` | Uniform AB2 integration from the encoder mean. Select `--solver euler` for forward Euler at every step. |

### Implementation details

The velocity field uses the three encoder and three decoder levels in Fig. 4. Retrain both networks with this release. Earlier checkpoints use a different GPS encoder or angular convention. The one-way contrastive objective follows Eq. (17).

- **Encoder.** Three stride-2 convolutions produce image features. A PointNet-style branch pools LiDAR features. The XY branch uses a 128-dimensional sinusoidal embedding and fully connected layers of widths 4096 and 2048 at the default channel shape. Four attention heads fuse the three tokens. The pooled features are reshaped to two 16 x 64 planes, then separate convolutions produce the mean and log-variance.
- **Flow.** Three encoder blocks reduce a 16 x 64 input to 8 x 32, 4 x 16 and 2 x 8. After the bottleneck, each decoder concatenates the matching encoder output, adds a projected time embedding, applies two convolutions and upsamples by two. The output has the original shape. This implementation uses residual blocks, batch normalization and nearest-neighbor upsampling. With base width 64 the encoder widths are 128, 256 and 512.
- **Joint loss.** Equation (16) sums squared velocity errors over both channel planes and antenna dimensions, then averages over samples. Each normalized prior sample queries the batch of normalized CSI targets. Cross-entropy selects the matching target using a learned inverse temperature capped at 100. Equation (18) sums the Gaussian regularizer over each sample and averages over the batch. It omits the conventional factor of 1/2. The default KL weight is 0.0001.
- **Inference.** The encoder mean initializes Algorithm 2. The flow uses seven equal steps by default. AB2 starts with one Euler step. To run standalone Euler on the same weights, use `python infer.py --checkpoint_dir outputs/demo --solver euler --n_steps 7`. Ground-truth CSI is used only for scoring and export.
- **MMW extensions.** The optional dual view adds two vehicle tokens using the shared image and LiDAR encoders.

Both networks are updated together on every batch by a single Adam optimizer. The two weight files in a run directory belong to the same jointly trained model. Inference loads both from `--checkpoint_dir`.

## Evaluation and outputs

Valid frames are sorted chronologically and divided into **80% training, 10% validation and 10% test**. Boundaries are rounded to the nearest frame while keeping all three sets nonempty. All links from a frame stay together, so link counts can differ from the frame ratios. Only training frames determine position normalization.

At each epoch the model evaluates the validation links with deterministic point sampling and seven-step AB2. The selection score is the arithmetic mean of per-link NMSE in linear units. A lower score saves the `_best` weights. Training stops after 50 consecutive epochs without a strict improvement. Set `--early_stop_patience 0` to disable early stopping. Test frames are excluded from optimization and model selection.

The run directory contains `config.json` with the frame assignments, `progress.json` with the latest and best scores, and latest and best checkpoints. Earlier two-way splits require retraining. Use trusted checkpoints only. Inference loads the saved settings and best weights by default. Use `--split val` for development and reserve `--split test` for final evaluation.

The script reports the dB value of the mean linear NMSE, matrix cosine similarity (Eq. 43), and aggregate NMSE for the initial prior and final prediction. Aggregate NMSE uses the ratio of total error energy to total target energy.

Relative save paths resolve under the checkpoint directory. The example writes `outputs/demo/predictions.npz` and a metadata JSON file with sample paths and positions. Keep local paths private. Install SciPy for optional MATLAB export with `--save predictions.mat`.

~~~python
import numpy as np

with np.load("outputs/demo/predictions.npz") as data:
    pred = data["csi_pred"]
    complex_csi = pred[:, 0] + 1j * pred[:, 1]
    print(complex_csi.shape, data["frames"])
~~~

The archive also contains `csi_true`, `prior_init`, `cav_indices` and `dataset_indices`. The real/imaginary planes use the training domain. Complex arrays `H_pred_spatial` and `H_true_spatial` store spatial CSI after the inverse transform. The default target has unit average power per complex entry. Predictions remain on the learned scale without post-normalization. They cannot be used as absolute-gain estimates. See [DATA.md](DATA.md) for scaling details.

## Source guide

| File | Purpose |
| --- | --- |
| [mmw_dataset.py](mmw_dataset.py) | Match frames, prepare CSI, normalize geometry and split frames |
| [fusion.py](fusion.py) | Encode image, points and positions, then fuse with multi-head attention |
| [flow.py](flow.py) | Predict the velocity field with a time-conditioned U-Net |
| [train.py](train.py) | Train the encoder and flow jointly |
| [infer.py](infer.py) | Integrate the learned flow, evaluate and export CSI |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Run the synthetic end-to-end test |

## Citation and acknowledgments

If you use Cross-Modal Flow in your research, please cite our paper.

```bibtex
@ARTICLE{11623723,
  author={Liang, Guangming and Yang, Mingjie and Liu, Dongzhu and Henderson, Paul and Hanzo, Lajos},
  journal={IEEE Transactions on Mobile Computing},
  title={Environment-Aware Channel Inference via Cross-Modal Flow: From Multimodal Sensing to Wireless Channels},
  year={2026},
  volume={25},
  number={11},
  pages={20965-20981},
  keywords={Modeling;Fluid flow;Learning (artificial intelligence);Multimodal sensors;Global Positioning System;Channel estimation;Timing;Complexity theory;Educational institutions;Laser radar;Environment-aware communications;multimodal sensing;pilot-free channel estimation;generative AI;flow matching;dynamic wireless environments},
  doi={10.1109/TMC.2026.3717110}}
```

We thank Mao et al. for making the Multimodal-Wireless dataset available. If you use the dataset, please also cite their paper using the BibTeX entry in [references.bib](references.bib).

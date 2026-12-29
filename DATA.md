# Preparing Multimodal-Wireless data

[Back to the README](README.md) | [Dataset website](https://le-liang.github.io/mmw/) | [Dataset toolkit](https://github.com/le-liang/Multimodal-Wireless)

Use the public Multimodal-Wireless data for this implementation. The custom simulation data from the channel inference paper are outside the scope of this release.

## Required subset

Choose sunny weather, Town03, T-junction, V2I, 28 GHz, 64 transmit and 16 receive antennas. Extract the sensor and channel archives. Point `--data_root` at the directory **above** `sunny`. Paths are case-sensitive on Linux. Training and inference detect the sensor and channel layouts independently. Any combination of the following layouts works. If both copies exist, the loader tries nested folders first and selects the first pair with matching links. It never merges copies.

| Directory | Path relative to the data root |
| --- | --- |
| Sensor, single | `sunny/Sensor Data/Town03/Town03_Tjunction_wiz_slope_seed42/` |
| Sensor, nested | `sunny/Sensor Data/Town03/Town03_Tjunction_wiz_slope_seed42/Town03_Tjunction_wiz_slope_seed42/` |
| Channel, single | `sunny/Channel Data/V2I/Nt_1_64_Nr_1_16_fc_28GHz/Town03/Town03_Tjunction/` |
| Channel, nested | `sunny/Channel Data/V2I/Nt_1_64_Nr_1_16_fc_28GHz/Town03/Town03/Town03_Tjunction/` |

For example, the default roadside view for frame 42 and vehicle 1 requires the following files. The frame number is illustrative.

| Root | File | Purpose |
| --- | --- | --- |
| Sensor | `scenes/000042.yaml` | Frame discovery |
| Sensor | `rsu_1/000042_camera0.png` | RGB input |
| Sensor | `rsu_1/000042.pcd` | ASCII point cloud with XYZ first |
| Sensor | `rsu_1/000042.yaml` | Roadside position |
| Sensor | `cav_1/000042.yaml` | Vehicle position |
| Channel | `cav_1/000042_paths.npz` | Complex multipath coefficients |

The loader iterates over numeric scene filenames and then over `cav_1,cav_2,cav_3,cav_4`. Incomplete links are skipped. To use only selected vehicles, pass e.g. `--cavs cav_1,cav_2`. For `--sensor_actor same`, supply the vehicle image and PCD in place of the roadside pair. For `both`, supply both pairs. Both position files are always required.

## Check the extraction before training

Run this from the repository root with the default layout. Change the path for a custom location.

~~~bash
python -c "from mmw_dataset import MMVTjunctionDataset; d=MMVTjunctionDataset(root='data/Multimodal-Wireless'); print(len(d), d[0]['channel'].shape)"
~~~

Expect a positive link count and a tensor of shape `[2, 16, 64]` for the default antenna configuration. If no links match, check the nested folders, six-digit frame prefixes, vehicle IDs and scenario names. Use at least three valid frames for the train/validation/test split. Ten frames give an exact 8:1:1 split. The optional `--max_samples` cap counts links before splitting, so a small cap may leave just one frame.

## Processing conventions

- RGB values are mapped to [-1, 1]. LiDAR points are sampled randomly in training and at evenly spaced indices during evaluation, centered and divided by 50. Short clouds repeat their last point.
- The loader reads XYZ from `sensors.GPS.location` or available pose metadata. It fits position bounds and the link distance scale on training frames. Only normalized vehicle X and Y enter the model. Other positions and link geometry are metadata. Held-out coordinates can lie outside the training range.
- The default `sum_paths` option sums complex `a` over paths. After removal of singleton dimensions the expected shape is `[Nr, Nt, L]`. The optional `steering` model also needs per-path `phi_t` and `phi_r` in radians. Both antenna dimensions must be divisible by eight.
- By default, the loader transforms spatial CSI to the angular domain using unitary positive-exponent DFT matrices as in Eqs. (1)-(3). The spatial export uses the matching inverse. Use `--channel_domain spatial` during training to skip this step.

## CSI normalization

By default, each nonzero complex channel matrix is normalized to have unit average power per entry. After path summation or steering and optional angular conversion, the loader computes one RMS magnitude per frame and vehicle link.

$$
s = \sqrt{\frac{1}{N_r N_t}\sum_{i,j}|H_{ij}|^2}, \qquad
\widetilde H = H/s, \qquad
\frac{1}{N_r N_t}\sum_{i,j}|\widetilde H_{ij}|^2 = 1.
$$

The real and imaginary planes share the same scale. To check a batch of stacked targets, use `(targets ** 2).sum(dim=1).mean(dim=(1, 2))`. For a 16 x 64 channel, the squared Frobenius norm is 1024. The unitary angular transform preserves this power. Zero matrices remain zero with divisor one. Non-finite power raises an error.

The loader supplies `channel_scale` as metadata only. Absolute link gain is removed. The predictor never receives the target scale and predictions are not rescaled to enforce unit power. Use `--normalize_channel false` during training for raw CSI. Checkpoints trained with the previous peak scaling require retraining for this objective.

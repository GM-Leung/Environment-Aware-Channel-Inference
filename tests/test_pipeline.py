"""Exercise joint training and inference using tiny, generated files in a temporary directory."""
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mmw_dataset import dft_matrix, cir_file_to_csi, normalize_complex_matrix, check_normalization
import infer
import train


def make_fixture(root, nested_sensor=True, nested_channel=True):
    sensor = root / "sunny/Sensor Data/Town03" / train.DEFAULT_SENSOR_SCENARIO
    if nested_sensor:
        sensor /= train.DEFAULT_SENSOR_SCENARIO
    channel = root / "sunny/Channel Data/V2I" / train.DEFAULT_CHANNEL_CONFIG / "Town03"
    if nested_channel:
        channel /= "Town03"
    channel /= train.DEFAULT_CHANNEL_SCENARIO
    (sensor / "scenes").mkdir(parents=True)
    rng = np.random.default_rng(42)
    for i in range(10):
        frame = f"{i:06d}"
        (sensor / "scenes" / (frame + ".yaml")).write_text("{}")
        for j, actor in enumerate(("rsu_1", "cav_1", "cav_2")):
            folder = sensor / actor
            folder.mkdir(exist_ok=True)
            loc = {"x": i * j, "y": j, "z": 100}
            (folder / (frame + ".yaml")).write_text(json.dumps({"sensors": {"GPS": {"location": loc}}}))
            Image.new("RGB", (32, 32), (i, j, 80)).save(folder / (frame + "_camera0.png"))
            (folder / (frame + ".pcd")).write_text("FIELDS x y z\nDATA ascii\n0 1 2\n2 1 0\n")
            if j:
                (channel / actor).mkdir(parents=True, exist_ok=True)
                a = rng.normal(size=(8, 8, 2)) + 1j * rng.normal(size=(8, 8, 2))
                np.savez(channel / actor / (frame + "_paths.npz"), a=a)


class PipelineTest(unittest.TestCase):
    def test_archive_layouts(self):
        manifest = None
        for sensor in (True, False):
            for channel in (True, False):
                with self.subTest(sensor=sensor, channel=channel):
                    with tempfile.TemporaryDirectory(prefix="m") as tmp:
                        root = Path(tmp)
                        make_fixture(root, sensor, channel)
                        ds = train.MMVTjunctionDataset(root=root)
                        manifest, groups = train.prepare_split(ds, manifest)
                        self.assertEqual(len(ds), 20)
                        self.assertEqual(ds[0]["channel"].shape, (2, 8, 8))
                        evaluation = infer.MMVTjunctionDataset(root=root, random_lidar=False)
                        infer.prepare_split(evaluation, manifest)
                        self.assertEqual(evaluation[groups["test"][0]]["frame"].item(), 9)

    def test_missing_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as error:
                train.MMVTjunctionDataset(root=tmp)
            for text in ("--data_root", "Sensor candidates", "Channel candidates"):
                self.assertIn(text, str(error.exception))

    @torch.no_grad()
    def test_default_shapes(self):
        torch.set_num_threads(2)
        encoder = train.VE_MultimodalityMMW().eval()
        flow = train.MiniUnet(base_channels=64).eval()
        mu, _ = encoder.encode_joint(
            torch.zeros(1, 3, 128, 128), encoder.pos_embedding(torch.ones(1, 2)),
            torch.zeros(1, 3, 1024)
        )
        shapes = []
        for module in (flow.maxpool1, flow.maxpool2, flow.maxpool3, flow.middle,
                       flow.upsample1, flow.upsample2, flow.upsample3):
            module.register_forward_hook(lambda m, inputs, y: shapes.append(tuple(y.shape[1:])))
        velocity = flow(mu, torch.zeros(1))
        self.assertEqual(shapes, [(128, 8, 32), (256, 4, 16), (512, 2, 8), (512, 2, 8),
                                  (256, 4, 16), (128, 8, 32), (64, 16, 64)])
        self.assertEqual(velocity.shape, (1, 2, 16, 64))
        self.assertTrue(torch.isfinite(velocity).all())

    def test_three_level_gradients(self):
        torch.set_num_threads(2)
        model = train.MiniUnet(base_channels=8)
        model(torch.randn(2, 2, 16, 64), torch.rand(2)).square().mean().backward()
        for block in (model.down1, model.down2, model.down3, model.middle,
                      model.up1, model.up2, model.up3):
            for layer in (block.conv1, block.conv2, block.fc):
                grad = layer.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 2, 12, 64), torch.rand(2))

    def test_ab2(self):
        # For v(t)=t, only the first Euler interval contributes integration error.
        for steps in (1, 2, 7):
            actual = infer.integrate(lambda x, t: t, torch.zeros(1), steps)
            self.assertAlmostEqual(actual.item(), (1 - steps ** -2) / 2, places=6)

    def test_euler(self):
        for steps in (1, 2, 7):
            actual = infer.integrate(lambda x, t: t, torch.zeros(1), steps, "euler")
            self.assertAlmostEqual(actual.item(), (1 - 1 / steps) / 2, places=6)

    def test_unit_power(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paths.npz"
            rng = np.random.default_rng(12)
            a = rng.normal(size=(16, 64, 3)) + 1j * rng.normal(size=(16, 64, 3))
            for gain in (1e-14, 1., 100.):
                np.savez(path, a=gain * a)
                for domain in ("angular", "spatial"):
                    planes, scale = cir_file_to_csi(path, channel_domain=domain)
                    raw, _ = cir_file_to_csi(path, channel_domain=domain, normalize=False)
                    self.assertAlmostEqual(np.mean(np.sum(planes ** 2, axis=0)), 1., places=6)
                    expected = np.linalg.norm(a.sum(axis=2)) * gain / 32
                    self.assertAlmostEqual(scale / expected, 1., places=5)
                    np.testing.assert_allclose(planes * scale, raw, rtol=1e-5, atol=1e-8 * gain)
        zeros = np.zeros((16, 64), dtype=np.complex64)
        result, scale = normalize_complex_matrix(zeros)
        np.testing.assert_array_equal(result, zeros)
        self.assertEqual(scale, 1.)
        with self.assertRaises(ValueError):
            check_normalization({"normalize_channel": True}, True)

    def test_direction(self):
        prior = torch.tensor([[1., 0.], [1., 0.], [0., 1.]]).view(3, 2, 1, 1)
        channel = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]).view_as(prior)
        logits = prior.flatten(1) @ channel.flatten(1).T
        targets = torch.arange(3)
        expected = torch.nn.functional.cross_entropy(logits, targets)
        reverse = torch.nn.functional.cross_entropy(logits.T, targets)
        self.assertGreater(abs(expected - reverse).item(), 0.01)
        loss = train.alignment_loss(channel, prior, 1, prior, prior, 0)
        torch.testing.assert_close(loss, expected)

    def test_early_stopping(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            out = root / "run"
            with patch.object(train, "validation_nmse", side_effect=[0.5, 0.3, 0.4, 0.3]):
                train.main(["--data_root", tmp, "--image_size", "32", "--num_points", "8",
                            "--base_channels", "8", "--batch_size", "16", "--epochs", "8",
                            "--early_stop_patience", "2", "--output_dir", str(out)])
            progress = json.loads((out / "progress.json").read_text())
            self.assertEqual((progress["epoch"], progress["best_epoch"]), (4, 2))
            self.assertEqual(progress["best_val_nmse"], 0.3)
            best = torch.load(out / "flow_matching_mmw_best.pth", map_location="cpu")
            latest = torch.load(out / "flow_matching_mmw.pth", map_location="cpu")
            self.assertEqual(int(best["middle.bn1.num_batches_tracked"]), 2)
            self.assertEqual(int(latest["middle.bn1.num_batches_tracked"]), 4)

    def test_spatial_round_trip(self):
        h = torch.randn(2, 16, 64, dtype=torch.complex64)
        fr, ft = [torch.from_numpy(dft_matrix(n)) for n in (16, 64)]
        angular = fr.conj().T @ h @ ft
        stacked = torch.stack([angular.real, angular.imag], dim=1)
        torch.testing.assert_close(infer.spatial_csi(stacked, "angular"), h)

    def test_gps_layers(self):
        encoder = train.VE_MultimodalityMMW()
        layers = [(m.in_features, m.out_features) for name, m in encoder.named_children()
                  if name.startswith("gpsEnc_") and isinstance(m, torch.nn.Linear)]
        self.assertEqual(layers, [(128, 4096), (4096, 2048)])

    def test_dft_sign(self):
        # A round trip alone would also pass with the opposite sign convention.
        self.assertAlmostEqual(dft_matrix(4)[1, 1], 0.5j, places=6)
        rng = np.random.default_rng(31)
        a = rng.normal(size=(16, 64, 2)) + 1j * rng.normal(size=(16, 64, 2))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            np.savez(path, a=a)
            planes, _ = cir_file_to_csi(path, channel_domain="angular", normalize=False)
        expected = np.fft.ifft(np.fft.fft(a.sum(-1), axis=0, norm="ortho"), axis=1, norm="ortho")
        np.testing.assert_allclose(planes[0] + 1j * planes[1], expected, atol=4e-6)

    def test_loss_reduction(self):
        for b in (1, 4, 128):
            ones = torch.ones(b, 2, 16, 64)
            zeros = torch.zeros_like(ones)
            self.assertEqual(train.cfm_loss(ones, zeros).item(), 2048)
            self.assertEqual(train.kl_loss(ones, zeros).item(), 2048)
            loss = train.alignment_loss(ones, ones, 1, ones, zeros, 1e-4)
            self.assertAlmostEqual(loss.item(), np.log(b) + 2048 * 1e-4, places=5)
        mu = torch.tensor([[1., 2.], [0., 0.]])
        logvar = torch.tensor([[0., 0.], [np.log(2.), 0.]], dtype=torch.float32)
        self.assertAlmostEqual(train.kl_loss(mu, logvar).item(), (6 - np.log(2)) / 2, places=6)

    def test_prediction_independent_of_labels(self):
        torch.set_num_threads(2)
        encoder = train.VE_MultimodalityMMW((8, 8), 32)
        flow = train.MiniUnet(base_channels=8)
        batch = dict(image=torch.randn(2, 3, 32, 32), target_gps=torch.rand(2, 3),
                     points=torch.randn(2, 8, 3), frame=torch.arange(2),
                     index=torch.arange(2), cav_index=torch.arange(2))
        args = SimpleNamespace(n_steps=3, solver="ab2")

        def predict(label):
            return infer.run_inference([dict(batch, channel=label)], encoder, flow, args, "cpu")["prediction"]

        labels = torch.randn(2, 2, 8, 8)
        torch.testing.assert_close(predict(labels), predict(-labels), rtol=0, atol=0)

    def test_joint_update(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            out = root / "run"
            train.set_seed(42)
            encoder = train.VE_MultimodalityMMW((8, 8), 32)
            flow = train.MiniUnet(base_channels=8)
            train.main(["--data_root", tmp, "--image_size", "32", "--num_points", "8",
                        "--base_channels", "8", "--batch_size", "16", "--epochs", "1",
                        "--seed", "42", "--output_dir", str(out)])
            for name, model, key in [
                ("ve_multimodality_mmw", encoder, "fc_mu.weight"),
                ("flow_matching_mmw", flow, "conv_out.weight"),
            ]:
                trained = torch.load(out / f"{name}_best.pth", map_location="cpu")
                self.assertFalse(torch.equal(trained[key], model.state_dict()[key]))

    def test_pipeline(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            common = ["--epochs", "1", "--batch_size", "4"]
            data = ["--data_root", tmp, "--image_size", "32", "--num_points", "8",
                    "--base_channels", "8", "--cavs", "cav_1,cav_2"]
            for actor in ("rsu_1", "both"):
                out = root / actor
                train.main(common + data + ["--sensor_actor", actor, "--output_dir", str(out)])
                cfg = json.loads((out / "config.json").read_text())
                self.assertEqual([cfg[k + "_count"] for k in ("train", "val", "test")], [16, 2, 2])
                self.assertEqual(cfg["split"]["frames"], {"train": list(range(8)), "val": [8], "test": [9]})
                self.assertEqual(cfg["dataset"]["gps_max"][0], 14)
                infer.main(["--checkpoint_dir", str(out), "--split", "val", "--save", "val.npz"])
                with np.load(out / "val.npz") as val:
                    np.testing.assert_array_equal(val["frames"], [8, 8])
                    err = ((val["csi_pred"] - val["csi_true"]) ** 2).sum((1, 2, 3))
                    energy = (val["csi_true"] ** 2).sum((1, 2, 3))
                    progress = json.loads((out / "progress.json").read_text())
                    self.assertAlmostEqual((err / energy).mean(), progress["best_val_nmse"], places=5)
                infer.main(["--checkpoint_dir", str(out), "--n_steps", "2", "--solver", "euler", "--save", "test.npz"])
                with np.load(out / "test.npz") as result:
                    np.testing.assert_array_equal(result["frames"], [9, 9])
                    self.assertEqual(result["csi_pred"].shape, (2, 2, 8, 8))
                    self.assertTrue(np.isfinite(result["csi_pred"]).all())
                    self.assertTrue(np.iscomplexobj(result["H_pred_spatial"]))
                    power = np.mean(np.abs(result["H_true_spatial"]) ** 2, axis=(1, 2))
                    np.testing.assert_allclose(power, 1., atol=1e-6)
                    self.assertEqual(result["H_pred_spatial"].shape, (2, 8, 8))
                self.assertTrue((out / "test.npz.metadata.json").exists())


if __name__ == "__main__":
    unittest.main()

"""Synthetic checks. All records are generated in memory or in temporary files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from sadr.compare import case_ap, compare
from sadr.demo import phantom
from sadr.inputs import attributes, prepare, roi_slices, sample_sites
from sadr.interpolation import reconstruct
from sadr.measurements import flipblock, offset, reflected
from sadr.metrics import choose_validation, ranking
from sadr.model import SADR, VARIANTS
from sadr.predict import infer
from sadr.run import run, train_slices

torch.set_num_threads(2)


class TestSADR(unittest.TestCase):
    def setUp(self):
        self.raw = phantom()
        self.spacing = np.array([0.3] * 3)
        self.vox = sample_sites(self.raw.size, 5, 3, 96)
        self.vox[:2] = [0, self.raw.size - 1]

    def test_site_alignment(self):
        result = prepare(self.raw, self.spacing, self.vox)
        q, x, (lo, hi, mu, sd) = attributes(self.raw, self.spacing, self.vox)
        gray = (np.clip(self.raw, lo, hi) - mu) / sd
        self.assertEqual(result["neighbors"].shape, (96, 8))
        self.assertFalse((result["neighbors"] == torch.arange(96)[:, None]).any())
        np.testing.assert_array_equal(result["near"][62], x[3])
        sm = gaussian_filter(gray, 1.5, mode="nearest")
        coords = np.clip(q[:, None] + offset[None] * 3, 0, np.array(gray.shape) - 1)
        expected = sm[tuple(np.moveaxis(coords, -1, 0))].T
        np.testing.assert_allclose(result["wide"], expected, atol=3e-5)
        for axes in [(0,), (1,), (0, 1)]:
            qr = q.copy()
            flip = torch.ones(1, 3, 1)
            for a in axes:
                qr[:, a] = gray.shape[a] - 1 - q[:, a]
                flip[:, a] = -1
            xr = prepare(
                np.flip(self.raw, axis=axes).copy(),
                self.spacing,
                np.ravel_multi_index(qr.T, gray.shape),
            )
            torch.testing.assert_close(
                flipblock(result["near"][None], flip)[0], xr["near"]
            )
            torch.testing.assert_close(
                reflected(result["wide"][None], flip)[0],
                xr["wide"],
                atol=3e-5,
                rtol=1e-5,
            )

    def test_idw(self):
        perturbed = self.raw.copy()
        observed = np.zeros(self.raw.size, bool)
        observed[self.vox] = True
        perturbed.ravel()[~observed] = 22
        a, b = [
            prepare(v, self.spacing, self.vox, "idw") for v in (self.raw, perturbed)
        ]
        self.assertTrue(torch.equal(a["near"], b["near"]))
        self.assertTrue(torch.equal(a["near"][62], a["x"][3]))
        self.assertFalse(
            torch.equal(
                a["near"], prepare(self.raw, self.spacing, self.vox, "near")["near"]
            )
        )
        # Six sites at distance 1 and twelve tied at sqrt(2) from the center.
        all_q = np.argwhere(np.ones((3, 3, 3)))
        d = ((all_q - 1) ** 2).sum(1)
        q = all_q[(d > 0) & (d < 3)]
        v = (((q - 1) ** 2).sum(1) == 2).astype(float)
        self.assertAlmostEqual(float(reconstruct((3, 3, 3), q, v)[1, 1, 1]), 0.5)

    def test_variants(self):
        sizes = {
            "sadr": 2712770,
            "near": 2699074,
            "idw": 2699074,
            "wide": 2700482,
            "patch32": 2692962,
        }
        base = SADR().state_dict()
        with torch.no_grad():
            for v in VARIANTS:
                model = SADR(v).eval()
                inputs = prepare(self.raw, self.spacing, self.vox, v)
                code = model.encode(**{k: z[None] for k, z in inputs.items()})
                self.assertEqual(code.shape, (1, 4 if v == "pvcnn" else 68, 96))
                if v in sizes:
                    self.assertEqual(
                        sum(p.numel() for p in model.parameters()), sizes[v]
                    )
                if v in ("near", "wide", "idw", "relations", "attributes"):
                    self.assertTrue(
                        all(
                            torch.equal(t, base[k])
                            for k, t in model.state_dict().items()
                        )
                    )

    def test_ap_and_fp(self):
        p = np.array([[0.6, 0.6, 0.9, 0.4], [0.9, 0.5, 0.3, 0.1]])
        y = np.array([[1, 0, 1, 0], [1, 0, 0, 0]], bool)
        t = y.copy()
        t[0, 2] = False
        scores = ranking(p, y, t, (0, 1))
        self.assertAlmostEqual(scores["AP"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(scores["ThinR_at_0"], 0.5)
        self.assertAlmostEqual(scores["ThinR_at_1"], 1.0)
        self.assertAlmostEqual(choose_validation(p, y, t)["dice"], 0.6)
        ap = case_ap(p, y, t, np.arange(2), np.array([[1, 1], [2, 0]]))
        np.testing.assert_allclose(ap, [scores["AP"], 0.5])

    def test_batch_and_box(self):
        for n in range(2, 25):
            sizes = [len(range(n)[s]) for s in train_slices(n)]
            self.assertEqual(sum(sizes), n)
            self.assertGreaterEqual(min(sizes), 2)
        instance = np.zeros((20,) * 3, bool)
        instance[0, 10, 19] = True
        self.assertEqual(instance[roi_slices(instance)].shape, (9, 17, 9))

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lines = ["path,group,split,seedkey,tooth"]
            rng = np.random.default_rng(32)
            for i, split in enumerate(["train", "train", "val", "test", "test"]):
                mask = rng.random(self.raw.shape) < 0.15
                np.savez(
                    root / f"{i}.npz",
                    raw=self.raw,
                    spacing=self.spacing,
                    y=mask,
                    thin=mask,
                )
                lines.append(f"{i}.npz,g{i},{split},{i},1")
            manifest = root / "fold.csv"
            manifest.write_text("\n".join(lines), encoding="utf8")
            dest = root / "experiment"
            run(manifest, dest, "sadr", "pulpy3d", "cpu", epochs=1, n_sites=96)
            test = dest / "test.npz"
            self.assertEqual(compare([(test, test)], draws=100), (0.0, 0.0, 0.0))
            self.assertTrue((dest / "model.pt").exists())
            with np.load(test, allow_pickle=False) as archive:
                np.savez(
                    root / "input.npz",
                    raw=self.raw,
                    spacing=self.spacing,
                    vox=archive["vox"][0],
                )
                infer(dest / "model.pt", root / "input.npz", root / "output.npz")
                with np.load(root / "output.npz", allow_pickle=False) as pred:
                    np.testing.assert_array_equal(pred["vox"], archive["vox"][0])
                    np.testing.assert_allclose(pred["p"], archive["p"][0], atol=1e-5)

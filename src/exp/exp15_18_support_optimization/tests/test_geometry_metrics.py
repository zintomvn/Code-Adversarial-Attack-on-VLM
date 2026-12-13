"""Synthetic CPU contracts only. No models, weights, network or CUDA."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT))
import geometry_metrics as metrics
import geometry_audit as audit


def png(value):
    stream=io.BytesIO()
    Image.fromarray(np.full((4,4,3),value,dtype=np.uint8)).save(stream,format='PNG')
    return stream.getvalue()


class GeometryTests(unittest.TestCase):
    def test_covariance_rank_and_rotation_invariance(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(12,24))
        q=np.linalg.qr(rng.normal(size=(24,24)))[0]
        left,_=metrics.geometry(x);right,_=metrics.geometry(x@q)
        self.assertEqual(left['centered_rank_upper_bound'],11)
        self.assertLessEqual(left['numerical_centered_rank'],11)
        np.testing.assert_allclose(left['spectrum'],right['spectrum'],atol=1e-12)
        self.assertAlmostEqual(left['effective_rank_entropy'],right['effective_rank_entropy'])

    def test_cross_modal_matched_identity(self):
        result=metrics.cross_modal(np.eye(8),np.eye(8))
        self.assertEqual(result['image_to_text_recall1'],1.)
        self.assertEqual(result['matched_minus_deranged_margin']['mean'],1.)
        self.assertEqual(result['unit_modality_mean_gap_l2'],0.)

    def test_native_concentration_depends_on_basis_but_cosine_does_not(self):
        x=np.array([[1.,0.],[1.,0.]])
        q=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
        original=metrics.contribution_concentration(x,x)
        rotated=metrics.contribution_concentration(x@q,x@q)
        self.assertEqual(original['top1_absolute_share']['mean'],1.)
        self.assertAlmostEqual(rotated['top1_absolute_share']['mean'],.5)
        self.assertAlmostEqual(original['signed_dot_in_reported_basis']['mean'],rotated['signed_dot_in_reported_basis']['mean'])

    def test_nonfinite_and_zero_features_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'finite'):metrics.geometry([[1,np.nan],[2,3]])
        with self.assertRaisesRegex(ValueError,'Zero'):metrics.geometry(np.zeros((4,3)))

    def test_group_margin_and_missing_labels_scope(self):
        x=np.array([[1.,0.],[1.,.01],[0.,1.],[.01,1.]])
        self.assertTrue(metrics.labeled_image_margin(x,['a','a','b','b'])['available'])
        self.assertFalse(metrics.labeled_image_margin(x,['a','b','c','d'])['available'])

    def test_manifest_rejects_benchmark_overlap_and_duplicate_captions(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);benchmark=root/'benchmark.zip'
            with ZipFile(benchmark,'w')as archive:
                for i in range(40):archive.writestr(f'{i}.png',png(i))
            rows=[]
            for i in range(4):
                raw=png(i+60);image=root/f'cal{i}.png';image.write_bytes(raw)
                caption=f'independent sample {i}'
                rows.append(dict(id=str(i),image_path=image.name,rgb_sha256=audit.rgb_digest(raw)[0],
                    caption=caption,caption_sha256=audit.sha(caption.encode()),split='fit'if i<2 else'validation'))
            manifest=root/'calibration.json';value=dict(schema='independent-clip-geometry-calibration-v1',
                caption_source='independent_llava',caption_provenance='synthetic test only',dataset_provenance='synthetic',rows=rows)
            def save():manifest.write_text(json.dumps(value))
            save()
            with patch.object(audit,'INPUT_SHA',audit.sha(benchmark.read_bytes())):
                checked,proof=audit.validate_calibration(manifest,benchmark,minimum_per_split=2)
                self.assertEqual(len(checked),4);self.assertEqual(proof['excluded_benchmark_rgb_count'],40)
                old=rows[0].copy();(root/'cal0.png').write_bytes(png(0));rows[0]['rgb_sha256']=audit.rgb_digest(png(0))[0];save()
                with self.assertRaisesRegex(ValueError,'overlaps'):audit.validate_calibration(manifest,benchmark,minimum_per_split=2)
                (root/'cal0.png').write_bytes(png(60));rows[0]=old
                rows[1]['caption']=old['caption'];rows[1]['caption_sha256']=old['caption_sha256'];save()
                with self.assertRaisesRegex(ValueError,'Duplicate caption'):audit.validate_calibration(manifest,benchmark,minimum_per_split=2)

    def test_molab_guard_precedes_checkpoint_imports(self):
        with patch.object(audit.sys,'platform','win32'):
            with self.assertRaisesRegex(RuntimeError,'restricted to MoLab'):audit.ensure_molab(Path('local'))


if __name__=='__main__':unittest.main()

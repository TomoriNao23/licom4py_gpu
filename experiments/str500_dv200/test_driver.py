"""CPU checks for the archive calendar, state history and data layout."""
from datetime import timedelta
import json
from pathlib import Path
import tempfile
import unittest

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from experiments.c1536.shards import load_group
from licom.ocean_step import midnight
from .checkpoint import KEYS, save, restore, check_restart
from .prepare import store
from .settings import config, plan, START, STOP, STEPS, SWITCH, END, DTC, PARAMS


class SegmentTests(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual((STEPS, SWITCH, END), (864, 731, 2557))
        self.assertEqual(START + timedelta(days=END), STOP)
        self.assertEqual(plan(0, 341), (0, 341))
        self.assertEqual(plan(341*STEPS, 500), (341, 390))
        self.assertEqual(plan(731*STEPS, None), (731, 1826))
        for step in (1, -STEPS, END*STEPS):
            with self.assertRaises(ValueError):
                plan(step, None)

    def test_layout(self):
        for nodes, ranks, mesh in ((1, 3, (3,1,1)), (6, 24, (6,2,2))):
            cfg = config(dict(SLURM_STEP_NUM_TASKS=ranks, SLURM_STEP_NUM_NODES=nodes), "nccl")
            self.assertEqual((cfg.pdev, cfg.px, cfg.py), mesh)
        with self.assertRaises(ValueError):
            config(dict(SLURM_STEP_NUM_TASKS=6, SLURM_STEP_NUM_NODES=1), "jax")

    def test_historical_corners(self):
        # Four disconnected pairs in the outer two ghost rings are valid.
        # The same pattern at the first halo or in a real column is invalid.
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            wet = np.zeros((6, 30, 12, 12))
            wet[:, :10, 2:-2, 2:-2] = 1.
            for tile, k, i, j in ((3, 12, -1, 0), (3, 15, -2, 1),
                                  (5, 12, -2, 1), (5, 15, -1, 0)):
                wet[tile, k, i, j] = 1.
            desc = store(folder, "topo", {"vit": wet})
            np.testing.assert_array_equal(np.load(folder / desc["vit"]["file"]), wet)
            for i in (2, 3, -3, -4):
                invalid = wet.copy()
                invalid[0, 15, i, 5] = 1.
                with self.assertRaises(ValueError):
                    store(folder, "topo", {"vit": invalid})

    def test_history(self):
        self.assertTrue(jax.config.x64_enabled)
        mesh = Mesh(np.array(jax.devices()[:1]).reshape(1,1,1), ("tile", "x", "y"))
        shard = NamedSharding(mesh, P('tile'))
        rng = np.random.default_rng(42)
        orig = {k: jax.device_put(rng.standard_normal(
            (1,4,10,10) if k in ('u','v','t','s','utf','vtf') else (1,10,10)), shard)
                for k in KEYS}
        state = midnight(orig)
        state['adv_on'] = np.int32(1)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            templates = {k: np.zeros_like(v) for k,v in state.items()}
            desc = store(folder, 'state', templates)
            template = load_group(folder, {'n':4, 'fields':{'state':desc}}, mesh, 'state')
            for seq, day in enumerate((341, 731, 761)):
                now = (START + timedelta(days=day)).isoformat()
                meta = dict(step=day*STEPS, time=now, init_sha256="input", physics=PARAMS)
                save(folder, state, meta, seq)
                actual, _ = restore(folder, template, "input", DTC, PARAMS)
                for name in KEYS:
                    np.testing.assert_array_equal(actual[name], orig[name])
            with self.assertRaises(ValueError):
                restore(folder, template, "wrong", DTC, PARAMS)
            with self.assertRaises(ValueError):
                restore(folder, template, "input", DTC, dict(PARAMS, div_visc_r=1/270))
            pointer = folder / 'latest.json'
            data = json.loads(pointer.read_text())
            data['step'] += STEPS
            pointer.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                restore(folder, template, "input", DTC, PARAMS)

    def test_diagnostics(self):
        row = dict(step=STEPS, time="2000-01-02T00:00:00", hmax=1., status="ok", violations=[])
        check_restart(dict(diagnostic=row), dict(row, hmax=1.+1.e-14))
        with self.assertRaises(ValueError):
            check_restart(dict(diagnostic=row), dict(row, hmax=1.1))

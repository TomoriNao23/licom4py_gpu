"""Small full-depth exercise with an independent 24-device JAX reference."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import json
from .remap import KEYS, DEPTH_FIELDS, _convert, _verify, migrate

STEP = 341 * 864

N, K = 16, 30


def data():
    rng = np.random.default_rng(20261223)
    values = {}
    for key in KEYS:
        shape = (6,) + ((K,) if key in DEPTH_FIELDS else ()) + (N+6, N+6)
        a = rng.normal(size=shape)
        a[..., 0, 0] = -0.0
        values[key] = a
    return values


def write_source(path, values):
    for i in range(3):
        part = {key: values[key][2*i:2*i+2] for key in KEYS}
        np.savez(path/f"block-{i:02d}.npz", position=[2*i,0,0], step=STEP, **part)


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def jax_check(values, target):
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=24"
    import jax
    from jax.sharding import Mesh
    from experiments.c1536.shards import distribute
    mesh = Mesh(np.array(jax.devices()).reshape(6,2,2), ("tile","x","y"))
    for name in KEYS:
        ref = distribute(mesh, N, 'state', name, values[name])
        for shard in ref.addressable_shards:
            with np.load(target/f"block-{shard.device.id:02d}.npz") as got:
                pos = [shard.index[i].start or 0 for i in (0,-2,-1)]
                np.testing.assert_array_equal(got['position'], pos)
                np.testing.assert_array_equal(got[name].view('u8'), np.asarray(shard.data).view('u8'))
    print("PASS independent reference from shards.distribute on a 6 x 2 x 2 JAX mesh")


def test_shards():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = base/'source'
        src.mkdir()
        dst = base/'target'
        values = data()
        write_source(src, values)
        result = _convert(src, dst, N, K, STEP)
        assert result["verified_arrays"] == 264
        assert result["verified_bytes"] == 24*(N//2+6)**2*(K*6+5)*8
        print("PASS verified all fields and halos", result)
        if "--jax" in sys.argv:
            jax_check(values, dst)
        reject(lambda: _convert(src, dst, N, K, STEP))
        reject(lambda: _convert(src, src, N, K, STEP))
        f = dst/'block-00.npz'
        with np.load(f) as file:
            a = dict(file)
        a['prev_advy'][0,0,0] = +0.0
        np.savez(f, **a)
        reject(lambda: _verify(src,dst,N,K,STEP))
        f = src/'block-02.npz'
        with np.load(f) as file:
            a = dict(file)
        for tag, b in [('step', STEP+1), ('position', [0,0,0]), ('t', a['t'].astype('f4')),
                       ('h0', a['h0'][:,:,:-1]), ('s', a['s']*np.nan)]:
            np.savez(f, **dict(a, **{tag:b}))
            empty = base/'empty'
            reject(lambda: _convert(src, empty, N, K, STEP))
            assert not list(empty.iterdir())
        print("PASS invalid step, wrong rank, wrong precision, shape error, NaN, modified halo, overwrite rejected")


def test_migrate():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        slot = root/"old"/"restart-1"
        dst = root/"new"
        slot.mkdir(parents=True)
        write_source(slot, data())
        clock = dict(time="2000-12-07T00:00:00", step=STEP)
        pointer = dict(directory=slot.name, **clock)
        meta = dict(blocks=3, mesh=[3,1,1], grid=N, dtc=100, dtb=5, gm=False, complete=True, **clock,
                    init_sha256="preserved", experiment="C768-STR500-DV200-cold",
                    variant="archive-rk3-dv200-legacy-coast-3x1x1",
                    diagnostic=dict(status="ok", violations=[], **clock),
                    physics=dict(div_visc_r=.005, vort_visc_r=.005, am_hor=0, wet_boundaries=False,
                                 full_rollback=True, use_div_visc=1, use_vort_visc=1))
        (slot/"restart.json").write_text(json.dumps(meta))
        latest = slot.parent/"latest.json"
        latest.write_text(json.dumps(dict(pointer, step=STEP+864)))
        reject(lambda: migrate(slot.parent, dst, _size=N))
        assert not dst.exists()
        latest.write_text(json.dumps(pointer))
        assert migrate(slot.parent, dst, _size=N)["bitwise_equal"]
        new = json.loads((dst/slot.name/"restart.json").read_text())
        assert new == dict(meta, blocks=24, mesh=[6,2,2], variant="archive-rk3-dv200-legacy-coast-6x2x2")
        reject(lambda: migrate(slot.parent, dst, _size=N))
        print("PASS atomic migration and unchanged diagnostics, step and source metadata")


if __name__ == '__main__':
    test_shards()
    test_migrate()

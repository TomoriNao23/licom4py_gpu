"""Compare WET scalar/vector ghost cells for one face per CPU device and a 3x3 cut."""
import sys
import jax
import numpy as np
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P
from licom.initial.ocean import exchanges, ocean_topography
from licom.kernel import Communication
from shards import distribute
assert jax.config.x64_enabled and jax.device_count() >= 54
with np.load(sys.argv[1]) as z:
    grid = {k:z[k] for k in z.files if k.startswith("k2e_") or k in
            ("a_sina", "a_l2c", "a_c2l", "c_dx", "d_dy")}
n = grid["a_sina"].shape[1]-6
rng = np.random.default_rng(20261215)
depth = rng.choice([0,1,6], (6,n,n), p=(.25,.25,.5)).astype("int32")
fields = tuple(rng.normal(size=(6,6,n+6,n+6)) for _ in range(3))
def configure(q):
    mesh = Mesh(np.array(jax.devices()[:6*q*q]).reshape(6,q,q), ("tile","x","y"))
    Communication.configure(3,n//q,n//q,mesh,"jax")
    return mesh
mesh = configure(1)
build = lambda k,g:ocean_topography(k, {"dzp": np.ones(6)}, g, wet_boundaries=True)
topo = jax.jit(shard_map(build,mesh=mesh,in_specs=(P("tile"),P("tile")),out_specs=P("tile"),
                         check_rep=False))(depth,grid)
topo = {k:np.asarray(topo[k]) for k in ("open_x", "mask","vit")}
def exchange(q):
    mesh = configure(q)
    def sub(group, key, value):
        return distribute(mesh,n,group,key,value)
    data = ({k:sub("grid",k,v) for k,v in grid.items()},
            {k:sub("topo",k,v) for k,v in topo.items()},
            *(sub("state","u",v) for v in fields))
    def call(g,t,x,y,z):
        scalar, vector = exchanges(g,q,q,topo=t)
        return scalar(x), *vector(y,z), *Communication.boundary_communication(y,z)
    spec = jax.tree.map(lambda x:x.sharding.spec,data)
    result = jax.jit(shard_map(call,mesh=mesh,in_specs=spec,out_specs=spec[-1],check_rep=False))(*data)
    return mesh, tuple(np.asarray(x) for x in result)
_, whole = exchange(1)
mesh, split = exchange(3)
for key,x,y in zip(("scalar","u","v","boundary_i","boundary_j"),whole,split):
    target = np.asarray(distribute(mesh,n,"state",key,x))
    if key.startswith("boundary_"):
        # C and D update their normal staggered endpoints, not ghost copies.
        m = n//3
        def owned(a):
            pieces = a.reshape(*a.shape[:-2],3,m+6,3,m+6)
            stop_i, stop_j = ((-2,-3) if key == "boundary_i" else (-3,-2))
            return pieces[...,3:stop_i,:,3:stop_j]
        target,y = owned(target),owned(y)
    absolute = np.abs(target-y)
    print(key,"max",absolute.max(),"count",np.count_nonzero(absolute),"index",
          np.unravel_index(absolute.argmax(),absolute.shape),flush=True)
    np.testing.assert_allclose(target,y,rtol=1.e-13,atol=1.e-13)

"""Numerical checks for split diagnostics and lossless midnight restart."""
from pathlib import Path
import tempfile
import numpy as np
import jax
from jax.sharding import Mesh, PartitionSpec as P
from jax.experimental.shard_map import shard_map
from licom.ocean_step import midnight
from checkpoint import save, restore
from diagnostics import diagnose,guard
from shards import distribute
from settings import PARAMS
rng = np.random.default_rng(42)
n = 24
shape = (6,n+6,n+6)
volume = (6,3,n+6,n+6)
grid = dict(a_da=rng.uniform(1.,2.,shape),a_c2l=rng.normal(size=shape+(2,2)))
topo = dict(dzph=np.ones(shape)*100.,vit=(rng.random(volume)>.12).astype(float))
state = {k:rng.normal(size=volume if k not in ("ub","vb","h0") else shape)
         for k in ("u","v","t","s","utf","vtf","ub","vb","h0")}
state = midnight(state,np.int32(0))
if jax.device_count() == 54:
    mesh = Mesh(np.array(jax.devices()).reshape(6,3,3),("tile","x","y"))
    data = tuple({k:distribute(mesh,n,name,k,v) for k,v in values.items()}
                 for name,values in (("state",state),("topo",topo),("grid",grid)))
    specs = jax.tree.map(lambda x:x.sharding.spec,data)
    result = jax.jit(shard_map(diagnose,mesh=mesh,in_specs=(*specs,P()),out_specs=P(),check_rep=False))(
                        *data,np.ones(3))
    def core(a): return a[...,3:-3,3:-3]
    c = grid["a_c2l"][:,3:-3,3:-3]
    u,v = (core(state[k][:,0]) for k in ("u","v"))
    vel = np.stack((c[...,0,0]*u+c[...,0,1]*v,c[...,1,0]*u+c[...,1,1]*v))
    wet = core(topo["vit"])[:,0]>0
    area = core(grid["a_da"])*wet
    valid = wet[:,1:-1,1:-1] & wet[:,:-2,1:-1] & wet[:,2:,1:-1]
    valid &= wet[:,1:-1,:-2] & wet[:,1:-1,2:]
    wmid = area[:,1:-1,1:-1]*valid
    residual = vel[...,1:-1,1:-1] - .25*(vel[...,:-2,1:-1]+vel[...,2:,1:-1]
                                         +vel[...,1:-1,:-2]+vel[...,1:-1,2:])
    for name,value in (("grid_residual_rms", np.sqrt((residual**2 * wmid).sum()/wmid.sum())),
                       ("surface_ke",.5*(vel**2*area).sum()/area.sum()),
                       ("grid_residual_count",valid.sum())):
        print(name, value, float(result[name]))
        np.testing.assert_allclose(float(result[name]),value,rtol=1.e-14)
else:
    assert jax.device_count()==1
    mesh = Mesh(np.array(jax.devices()).reshape(1,1,1),("tile","x","y"))
    arrays = {k:distribute(mesh,n,"state",k,v) for k,v in state.items()}
    with tempfile.TemporaryDirectory(dir=".") as name:
        path = Path(name)
        for i in range(1,4):
            info = dict(step=i*576,time=f"2115-01-0{i+1}T00:00:00",init_sha256="check", physics=PARAMS)
            save(path,arrays,info,i)
            result,meta = restore(path,arrays,"check",150,False,PARAMS)
            assert meta["step"] == info["step"] and sorted(result) == sorted(state)
            for k, v in state.items():
                assert v.tobytes() == np.asarray(result[k]).tobytes(), k
        print("PASS",len(state),"fields, two rotating slots, three midnight saves")


nominal = dict(hmin_total=1.,umax=.1,ubar_max=.4,hmax=.25,
               u_dry=1.e-13,ubar_dry=1.e-14,closed_max=1.e-12)
assert not guard(nominal)
for key,x in (("umax",21.),("ubar_max",23.),("hmax",21.),("hmin_total",0.),
              ("u_dry",1.e-8),("ubar_dry",1.e-8),("closed_max",1.e-8),("ke",float("nan"))):
    assert len(guard(dict(nominal, **{key:x})))==1
print("PASS guard, including roundoff tolerance")

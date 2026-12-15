"""Global FP64 diagnostics over native wet interiors, omitting duplicated ghosts."""
import jax
import jax.numpy as j

def diagnose(state, topo, grid, dz):
    axes = ("tile", "x", "y")
    def core(a):
        return a[...,3:-3,3:-3]
    mask = topo["vit"] > 0
    wet = core(mask)
    surface = wet[:,0]
    area = core(grid["a_da"]) * surface
    vol = area[:,None] * wet * dz[:,None,None]
    h = core(state["h0"])
    t, s = core(state["t"]), 35. + 1000.*core(state["s"])
    rotation = grid["a_c2l"][:,3:-3,3:-3]
    def speed(u,v,c):
        east = c[...,0,0]*u + c[...,0,1]*v
        north = c[...,1,0]*u + c[...,1,1]*v
        return j.hypot(east,north)
    uv = speed(core(state["u"]),core(state["v"]),rotation[:,None])
    bar = speed(core(state["ub"]),core(state["vb"]),rotation)
    coastal = wet & ~core(j.roll(mask,1,-2) & j.roll(mask,-1,-2)
                          & j.roll(mask,1,-1) & j.roll(mask,-1,-1))
    def peak(a,cond):
        return j.max(j.where(cond,j.abs(a),0.))
    # As in viscosity_experiment.surface_stats, exclude tile edges and coastlines.
    # Shared internal halos need no interpolation and may be used on block cuts.
    c = grid["a_c2l"]
    u, v = state["u"][:,0], state["v"][:,0]
    vel = j.stack((c[...,0,0]*u+c[...,0,1]*v, c[...,1,0]*u+c[...,1,1]*v))
    mid = core(vel)
    residual = mid - .25*core(j.roll(vel,1,-2) + j.roll(vel,-1,-2)
                              + j.roll(vel,1,-1) + j.roll(vel,-1,-1))
    def inside(size, axis):
        loc = j.arange(size) + jax.lax.axis_index(axis)*size
        return (loc > 0) & (loc < size*jax.lax.psum(1,axis)-1)
    valid = (surface & ~coastal[:,0] & inside(surface.shape[-2],"y")[:,None]
             & inside(surface.shape[-1],"x")[None,:])
    weights = area*valid
    closed = []
    for key, axis in (("utf",-2), ("vtf",-1)):
        faces = (...,slice(3,-2),slice(3,-3)) if axis == -2 else (...,slice(3,-3),slice(3,-2))
        closed.append(peak(state[key][faces], ~(mask & j.roll(mask,1,axis))[faces]))
    peaks = dict(umax=peak(uv,wet),umax_coast=peak(uv,coastal),u_dry=peak(uv,~wet),
                 ubar_max=peak(bar,surface),ubar_dry=peak(bar,~surface),hmax=peak(h,surface),
                 h0_hi=j.max(j.where(surface,h,-j.inf)),
                 closed_max=j.maximum(*closed),
                 tmax=j.max(j.where(wet,t,-j.inf)),smax=j.max(j.where(wet,s,-j.inf)))
    mins = dict(tmin=j.min(j.where(wet,t,j.inf)),smin=j.min(j.where(wet,s,j.inf)),
                h0_lo=j.min(j.where(surface,h,j.inf)),
                hmin_total=j.min(j.where(surface,h+core(topo["dzph"]),j.inf)))
    totals = dict(volume=vol.sum(), area=area.sum(), wet_count=wet.sum(dtype=j.float64),
                  hsum=(area*h).sum(), hsq=(area*h*h).sum(), tsum=(vol*t).sum(),
                  ssum=(vol*s).sum(), kinetic=(vol*uv*uv).sum(),
                  coast_v=(vol*coastal).sum(), coast_u=(vol*coastal*uv*uv).sum())
    totals.update(surface_energy=(mid**2*area).sum(), residual_energy=(residual**2*weights).sum(),
                  valid_area=weights.sum(),valid_count=valid.sum(dtype=j.float64))
    def reduce(values, fn):
        return dict(zip(values,fn(j.stack(list(values.values())),axes)))
    d = reduce(totals,jax.lax.psum)
    return dict(**reduce(peaks,jax.lax.pmax),**reduce(mins,jax.lax.pmin),
                volume=d["volume"],wet_count=d["wet_count"],
                surface_ke=.5*d["surface_energy"]/d["area"],
                grid_residual_rms=j.sqrt(d["residual_energy"]/d["valid_area"]),
                grid_residual_count=d["valid_count"],
                hmean=d["hsum"]/d["area"],hrms=j.sqrt(d["hsq"]/d["area"]),
                tmean=d["tsum"]/d["volume"],smean=d["ssum"]/d["volume"],
                ke=.5*d["kinetic"]/d["volume"],
                u_rms_coast=j.sqrt(d["coast_u"]/j.maximum(1.,d["coast_v"])))


# The speed and SSH cutoffs match scripts/viscosity_experiment.py.
# Cold starts have zero velocity. WET explicitly zeros dry cells and blocked faces.
# Allow numerical noise many orders below the smallest flow of interest.
LIMITS = dict(speed_m_s=20., abs_ssh_m=20., dry_and_closed_m_s=1.e-10)

def guard(row):
    """Return all offending values so a stop is attributable in status.json."""
    import math
    reasons = []
    for key, value in row.items():
        if isinstance(value, (int,float)) and not math.isfinite(value):
            reasons.append(f"nonfinite {key}")
    if row["hmin_total"] <= 0.:
        reasons.append(f"nonpositive total depth {row['hmin_total']} m")
    for key in ("umax","ubar_max"):
        if row[key] > LIMITS["speed_m_s"]:
            reasons.append(f"extreme {key} {row[key]} m/s")
    if row["hmax"] > LIMITS["abs_ssh_m"]:
        reasons.append(f"extreme absolute SSH {row['hmax']} m")
    for key in ("u_dry","ubar_dry","closed_max"):
        if row[key] > LIMITS["dry_and_closed_m_s"]:
            reasons.append(f"wet mask violation {key} {row[key]} m/s")
    return reasons

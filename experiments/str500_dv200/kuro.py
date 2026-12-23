"""Small native-grid samples for the Kuroshio extension, using owned surface cells.

Each successful model day contributes one end-of-day snapshot to a segmented
monthly mean. Segments close at every checkpoint, so a resumed month is
recombined with sample-count weights. Snapshots are written at calendar
month ends and at checkpoints only. Omit uncommitted times after a failure.
"""
from datetime import timedelta
from pathlib import Path
import numpy as np

BOUNDS = (130., 160., 25., 45.)


def _write(path, **arrays):
    # Publish only complete zip streams. Output directory is unique per job.
    tmp = path.with_suffix('.tmp')
    with tmp.open('xb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def _local(x):
    return x.addressable_data(0)


def _sample(field, ij, level=False):
    a = _local(field)
    surface = a[:, 0] if level else a
    return np.asarray(surface)[:,3:-3,3:-3][ij]


class Region:
    def __init__(self, path, rank, pos, n, grid, topo):
        self.path = Path(path)
        self.rank = rank
        self.days = 0
        self.last = None
        self.saved = None
        # Each rank owns two whole faces or one quadrant. Keep the
        # local face index in every selection, including the wet mask.
        xy = np.asarray(_local(grid['a_pt']))[:,3:-3,3:-3]
        faces, m = xy.shape[:2]
        assert xy.shape == (faces,m,m,2) and n%m==0
        tile, i, j = pos
        assert i%(m+6)==j%(m+6)==0
        i0, j0 = i//(m+6)*m, j//(m+6)*m
        assert 0<=tile<=6-faces and 0<=i0<=n-m and 0<=j0<=n-m
        lon = np.rad2deg(xy[...,0]) % 360.
        lat = np.rad2deg(xy[...,1])
        west, east, south, north = BOUNDS
        ij = np.nonzero((lon>=west)&(lon<=east)&(lat>=south)&(lat<=north))
        self.ij = ij
        self.size = ij[0].size
        if not self.size:
            return
        self.rot = np.asarray(_local(grid['a_c2l']))[:,3:-3,3:-3][ij]
        self.wet = _sample(topo['kmt'],ij)>0
        self.total = np.zeros((4,self.size),np.float64)
        face, row, col = ij
        index = ((tile+face)*n+i0+row)*n + j0+col
        _write(self.path/f'grid-{rank:02d}.npz', idx=index.astype(np.int32), lon=lon[ij],
               lat=lat[ij], wet=self.wet, area=_sample(grid['a_da'],ij), n=n, pos=pos)

    def append(self, state, now, step, day):
        if not self.size:
            return
        # The speed is calculated before time averaging in geographic axes.
        u,v = (_sample(state[key],self.ij,True) for key in ('u','v'))
        east,north = (self.rot[:,p,0]*u + self.rot[:,p,1]*v for p in (0,1))
        fields = np.stack((_sample(state['h0'],self.ij), east, north, np.hypot(east,north)))
        if not np.isfinite(fields[:,self.wet]).all():
            raise FloatingPointError(f'nonfinite Kuroshio sample, rank {self.rank}, step {step}')
        fields[:,~self.wet] = np.nan
        if not self.days:
            self.first = day
        else:
            assert self.first+self.days == day
        self.days += 1
        self.total += fields
        self.last = (now,step,day,fields)
        if now.day==1:
            self.snapshot()
            self.flush()

    def snapshot(self):
        if self.last is None:
            return
        now,step,day,fields = self.last
        if self.saved == day:
            return
        _write(self.path/f'day-{day:05d}-{self.rank:02d}.npz', day=day, step=step,
               time=now.isoformat(), h=fields[0].astype('f4'), u=fields[1].astype('f4'),
               v=fields[2].astype('f4'), speed=fields[3].astype('f4'))
        self.saved = day

    def flush(self):
        if not self.days:
            return
        now,step,day,_ = self.last
        assert self.first+self.days-1 == day
        # E.g. 2000-02-01T00:00:00 marks the end of 31 January.
        month = (now - timedelta(days=1)).strftime('%Y-%m')
        mean = (self.total/self.days).astype('f4')
        _write(self.path/f'mean-{self.first:05d}-{day:05d}-{self.rank:02d}.npz',
               month=month, count=self.days, day0=self.first, day1=day, last_step=step,
               last_time=now.isoformat(), h=mean[0], u=mean[1], v=mean[2], speed=mean[3])
        self.total.fill(0.)
        self.days = 0

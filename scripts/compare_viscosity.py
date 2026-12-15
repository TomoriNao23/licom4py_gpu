"""Compare three LICOM C192 runs on matching daily records and native-grid snapshots."""
import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path

import numpy as np


START = datetime(2115, 1, 1)
DECADE = (datetime(2125, 1, 1) - START).days
CASES = ('dv', 'wet', 'old')
WET_COUNTS = {'dv': 4182034, 'wet': 4182034, 'old': 4183501}
PEAKS = ('umax', 'umax_coast', 'hmax', 'hrms', 'ke', 'u_dry', 'ubar_dry', 'closed_max')
MEANS = ('hrms', 'ke', 'tmean', 'smean')
REQUIRED = set(PEAKS + MEANS + ('hmin_total', 'wet_count'))


def midnight(day):
    return START + timedelta(days=day)


def read_daily(folder, case, target, issues):
    rows = {}
    path = folder / 'daily.jsonl'
    if not path.is_file():
        issues.append(f'{case} 缺少 daily.jsonl')
        return rows
    with path.open(encoding='utf-8') as log:
        for i, line in enumerate(log, 1):
            try:
                row = json.loads(line)
                day = row['day']
                if type(day) is not int or day < 0:
                    raise ValueError('day')
                if day > target:
                    continue
                if row['time'] != midnight(day).isoformat() or row['step'] != 72 * day:
                    raise ValueError('时间或步数不符')
                if not REQUIRED.issubset(row):
                    raise ValueError('缺少日诊断量')
                if not all(math.isfinite(x) for k, x in row.items() if k != 'time'):
                    raise ValueError('非有限值')
                if day in rows:
                    raise ValueError(f'第{day}日重复，保留首条有效记录')
                rows[day] = row
            except (KeyError, TypeError, ValueError, OverflowError) as err:
                issues.append(f'{case} 日志第{i}行跳过，{err}')
    if any(row['wet_count'] != WET_COUNTS[case] for row in rows.values()):
        issues.append(f'{case} 湿格数与预期{WET_COUNTS[case]}不符')
    for key in ('u_dry', 'closed_max') + (() if case == 'old' else ('ubar_dry',)):
        if any(row[key] != 0 for row in rows.values()):
            issues.append(f'{case} 检出非零{key}，保留日诊断')
    guards = sorted(d for d, r in rows.items()
                    if r['hmin_total'] <= 0 or r['umax'] > 20 or r['hmax'] > 20)
    if guards:
        issues.append(f'{case} 首次触发日检查阈值为第{guards[0]}日，保留有限极值')
    return rows


def summary(rows, days, base):
    samples = [rows[d] for d in days]
    peaks = {k: max(samples, key=lambda row: row[k]) for k in PEAKS}
    last = samples[-1]
    result = {k: row[k] for k, row in peaks.items()}
    result.update({k + '_day': row['day'] for k, row in peaks.items()})
    result['hmin_total'] = min(r['hmin_total'] for r in samples)
    for k in MEANS:
        result['mean_' + k] = math.fsum(r[k] for r in samples) / len(samples)
        result['end_' + k] = last[k]
        result['delta_' + k] = last[k] - rows[base][k] if base in rows else None
    # Optional online diagnostics use each run's own mask and reset annually.
    # Never average the running EKE values or substitute them for snapshot EKE.
    if 'surface_samples' in last:
        result['native_surface_at_end'] = {k: last.get(k) for k in
                                           ('surface_samples', 'surface_eke', 'surface_ke', 'grid_residual_rms')}
    return result


def period(logs, common, start, stop):
    days = [d for d in common if start < d <= stop]
    return dict(start_exclusive=start, end_inclusive=stop, days=len(days),
                complete=len(days) == stop - start, first=days[0] if days else None,
                last=days[-1] if days else None,
                cases={k: summary(log, days, start if start in common else None)
                       for k, log in logs.items()} if days else {})


def grid_metrics(path, shape):
    with np.load(path, allow_pickle=False) as data:
        area, matrix = (np.asarray(data[k], dtype=np.float64) for k in ('a_da', 'a_c2l'))
    tile, ni, nj = shape
    if area.shape == (tile, ni + 6, nj + 6):
        area, matrix = area[:, 3:-3, 3:-3], matrix[:, 3:-3, 3:-3]
    if area.shape != shape or matrix.shape != shape + (2, 2):
        raise ValueError('网格度量与快照尺寸不符')
    return area, matrix


def geographic(u, v, matrix):
    return np.stack((matrix[..., 0, 0] * u + matrix[..., 0, 1] * v,
                     matrix[..., 1, 0] * u + matrix[..., 1, 1] * v))


def coastal_depth(kmt):
    """Minimum KMT of cardinal neighbors, including rotated cubed-sphere seams."""
    # Topology.generate_edges uses x on the last array axis (E/W), y on
    # the penultimate one (N/S). NetCDF dimension names alone are ambiguous.
    pad = np.pad(kmt, ((0, 0), (1, 1), (1, 1)), mode='edge')
    if len(kmt) == 6:
        for i in range(6):
            j, k = (i + 1) % 6, (i + 2) % 6
            if i % 2:
                pad[i, 1:-1, -1], pad[j, 1:-1, 0] = kmt[j, :, 0], kmt[i, :, -1]
                pad[i, -1, 1:-1], pad[k, 1:-1, 0] = kmt[k, ::-1, 0], kmt[i, -1, ::-1]
            else:
                pad[i, -1, 1:-1], pad[j, 0, 1:-1] = kmt[j, 0, :], kmt[i, -1, :]
                pad[i, 1:-1, -1], pad[k, 0, 1:-1] = kmt[k, 0, ::-1], kmt[i, ::-1, -1]
    return np.minimum.reduce((pad[:, :-2, 1:-1], pad[:, 2:, 1:-1],
                              pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]))


def native_stats(ds, kmt, area, matrix, h):
    """Recover instantaneous diagnostics when a historical run lacks daily.jsonl."""
    def read(name):
        x = np.asarray(np.ma.filled(ds[name][:], np.nan), dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f'{name}含缺测或非有限值')
        return x

    # Native z is (top + bottom)/2, positive upward, top interface at zero.
    z = read('z')
    interfaces = np.zeros(len(z) + 1)
    for k, center in enumerate(z):
        interfaces[k+1] = 2*center - interfaces[k]
    dz = -np.diff(interfaces)
    if not (dz > 0).all():
        raise ValueError('层厚非正')
    levels = np.arange(len(z))[:, None, None]
    wet = levels < kmt[:, None]
    coast = wet & (levels >= coastal_depth(kmt)[:, None])
    surface = kmt > 0
    vol = area[:, None] * dz[:, None, None] * wet
    weights = vol / vol.sum()
    speed = np.hypot(*geographic(read('u'), read('v'), matrix[:, None]))
    bar = np.hypot(*geographic(read('ub'), read('vb'), matrix))
    return dict(umax=float(speed[wet].max()), umax_coast=float(speed[coast].max(initial=0)),
                u_dry=float(speed[~wet].max(initial=0)), ubar_dry=float(bar[~surface].max(initial=0)),
                hmax=float(np.abs(h[surface]).max()),
                hrms=float(np.sqrt(np.average(h[surface]**2, weights=area[surface]))),
                ke=float(0.5 * np.sum(speed**2 * weights)), tmean=float(np.sum(read('t') * weights)),
                smean=float(35 + 1000*np.sum(read('s') * weights)), wet_count=int(wet.sum()))


def read_snapshot(path, day, case, grid, metrics, row, issues):
    from netCDF4 import Dataset

    with Dataset(path) as ds:
        if ds.model_time != midnight(day).isoformat():
            raise ValueError('快照时刻不符')
        kmt = ds['kmt'][:]
        if (kmt.ndim != 3 or np.ma.is_masked(kmt) or
                not np.all((kmt >= 0) & (kmt <= len(ds.dimensions['z'])) & (kmt == np.floor(kmt)))):
            raise ValueError('无效的KMT')
        kmt = np.asarray(kmt)
        area, matrix = grid if grid is not None else grid_metrics(metrics, kmt.shape)
        h, u, v = (np.asarray(np.ma.filled(x, np.nan), dtype=float)
                   for x in (ds['h0'][:], ds['u'][:, 0], ds['v'][:, 0]))
        if any(x.shape != kmt.shape for x in (h, u, v, area)):
            raise ValueError('表层变量尺寸不符')
        velocity = geographic(u, v, matrix)
        valid = (kmt > 0) & (area > 0) & np.isfinite(area) & np.isfinite(h)
        valid &= np.isfinite(velocity).all(axis=0)
        if not valid.any():
            raise ValueError('没有可用湿点')
        if not valid[kmt > 0].all():
            issues.append(f'{case} 第{day}日有{int(((kmt > 0) & ~valid).sum())}个湿点缺测或非有限')
        # Daily diagnostics are instantaneous samples at the same midnight.
        if row is not None:
            stats = {x: row[x] for x in sorted(REQUIRED)}
        else:
            stats = None
            try:
                if not valid[kmt > 0].all():
                    raise ValueError('缺少部分湿点')
                stats = native_stats(ds, kmt, area, matrix, h)
            except (KeyError, ValueError, IndexError, OSError, RuntimeError) as err:
                issues.append(f'{case} 第{day}日仅保留表层对照，{err}')
        velocity[:, ~valid] = 0.
        if stats is not None:
            stats['surface_ke'] = float(.5 * np.average(
                np.sum(velocity[:, valid]**2, axis=0), weights=area[valid]))
            # Use exactly the pilot's interior stencil: four wet neighbors and
            # no tile edges. A larger residual can also reflect sharper fronts.
            inner = (valid[:, 1:-1, 1:-1] & valid[:, :-2, 1:-1] & valid[:, 2:, 1:-1]
                     & valid[:, 1:-1, :-2] & valid[:, 1:-1, 2:])
            if inner.any():
                east_west = velocity[..., 1:-1, :-2] + velocity[..., 1:-1, 2:]
                north_south = velocity[..., :-2, 1:-1] + velocity[..., 2:, 1:-1]
                residual = velocity[..., 1:-1, 1:-1] - .25 * (east_west + north_south)
                stats['grid_residual_rms'] = float(np.sqrt(np.average(
                    np.sum(residual[:, inner]**2, axis=0), weights=area[:, 1:-1, 1:-1][inner])))
        return (area, matrix), (valid, h, velocity), stats


class Variance:
    """Online temporal population variance, retaining the shared mask across dates."""
    def __init__(self):
        self.days = []

    def add(self, day, valid, velocity):
        self.days.append(day)
        if len(self.days) == 1:
            self.mask = valid.copy()
            self.mean = velocity
            self.m2 = np.zeros_like(velocity)
            return
        self.mask &= valid
        delta = velocity - self.mean
        self.mean += delta / len(self.days)
        self.m2 += delta * (velocity - self.mean)

    def report(self, area, expected, cases):
        points = int(self.mask.sum()) if self.days else 0
        values = None
        if len(self.days) >= 2 and points:
            variance = self.m2[:, :, self.mask].sum(axis=1) / len(self.days)
            ke = 0.5 * np.average(variance, weights=area[self.mask], axis=1)
            values = dict(zip(cases, map(float, ke)))
        return dict(days=self.days, expected=expected, complete=self.days == expected,
                    points=points, ke_m2_s2=values)


class MatchedSnapshots:
    """Track each pair independently so a shorter third run cannot truncate it."""
    def __init__(self, cases):
        self.cases = cases
        self.spatial = []
        self.annual, self.early = Variance(), Variance()

    def add(self, day, fields, area, years, issues):
        if not all(k in fields for k in self.cases):
            return
        valid = np.logical_and.reduce([fields[k][0] for k in self.cases])
        if not valid.any():
            issues.append(f'第{day}日{self.cases}无共同湿点')
            return
        weights = area[valid]
        _, h0, v0 = fields['wet']
        rms = {}
        for case in self.cases:
            if case == 'wet':
                continue
            _, h, v = fields[case]
            dh = h[valid] - h0[valid]
            du = v[:, valid] - v0[:, valid]
            rms[case] = dict(ssh_m=float(np.sqrt(np.average(dh**2, weights=weights))),
                             velocity_m_s=float(np.sqrt(np.average((du**2).sum(axis=0), weights=weights))))
        self.spatial.append(dict(day=day, date=midnight(day).date().isoformat(),
                                 points=int(valid.sum()), area_m2=float(weights.sum()), rms_vs_wet=rms))
        if day in years or day in (1, 7, 30):
            group = self.annual if day in years else self.early
            group.add(day, valid, np.stack([fields[k][2] for k in self.cases]))

    def report(self, area, expected, years):
        return dict(cases=list(self.cases), expected_days=expected, spatial=self.spatial,
                    complete=len(self.spatial) == len(expected),
                    interannual=self.annual.report(area, years, self.cases),
                    first_month=self.early.report(area, [1, 7, 30], self.cases))


def snapshots(folders, metrics, logs, years, target, issues):
    groups = dict(all=MatchedSnapshots(CASES), wet_old=MatchedSnapshots(('wet', 'old')),
                  dv_wet=MatchedSnapshots(('dv', 'wet')))
    grid = None
    samples = []
    expected = sorted(d for d in {1, 7, 30, 90, 180, target, *years} if d <= target)
    for day in expected:
        fields, stats = {}, {}
        for case, folder in folders.items():
            path = folder / f'day{day:05d}_{midnight(day):%Y%m%d}.nc'
            if not path.is_file():
                path = folder / f'day{day:05d}.nc'
            if not path.is_file():
                continue
            try:
                grid, fields[case], stats[case] = read_snapshot(
                    path, day, case, grid, metrics, logs[case].get(day), issues)
            except (OSError, KeyError, ValueError, IndexError, AttributeError, RuntimeError, ImportError) as err:
                issues.append(f'{case} 第{day}日快照跳过，{err}')
        if fields:
            samples.append(dict(day=day, cases=stats))
            for group in groups.values():
                group.add(day, fields, grid[0], years, issues)
    reports = {k: group.report(grid[0] if grid else None, expected, years) for k, group in groups.items()}
    return reports.pop('all'), reports, samples


def compare(folders, metrics, target=DECADE):
    issues = []
    folders = {k: path for k, path in folders.items() if path is not None}
    logs = {k: read_daily(path, k, target, issues)
            if (path / 'daily.jsonl').is_file() else {} for k, path in folders.items()}
    daily = {k: log for k, log in logs.items() if any(log)}
    common = sorted(set.intersection(*(set(log) for log in daily.values()))) if len(daily) >= 2 else []
    years = [(datetime(y, 1, 1) - START).days
             for y in range(START.year + 1, midnight(target).year + 1)]
    boundaries = [0, *years]
    if target != boundaries[-1]:
        boundaries.append(target)
    matched, pairs, samples = snapshots(folders, metrics, logs, years, target, issues)
    progress = {}
    for k in CASES:
        log = logs.get(k, {})
        progress[k] = dict(path=str(folders[k]) if k in folders else None,
                           first=min(log, default=None), last=max(log, default=None),
                           days=len(log) - (0 in log) if log else None,
                           daily_complete=len(log) == target + 1 if log else None,
                           snapshot_days=[s['day'] for s in samples if k in s['cases']],
                           initial={x: log[0][x] for x in sorted(REQUIRED)} if 0 in log else None)
    if not logs.get('wet'):
        issues.append('wet 缺少有效日报')
    return dict(start=START.date().isoformat(), target_days=target, metrics=str(metrics),
                reference='wet', progress=progress, common_days=common, daily_cases=list(daily),
                overall=period(daily, common, 0, target),
                annual=[period(daily, common, a, b) for a, b in zip(boundaries, boundaries[1:])],
                snapshots=matched, pairs=pairs, instantaneous=samples, issues=issues,
                data_complete=len(common) == target + 1 and 'dv' in daily and matched['complete'] and not issues)


def markdown(result):
    overall, snaps = result['overall'], result['snapshots']
    lines = ['# C192三组黏性试验比较', '',
             f"起点{result['start']}，目标{result['target_days']}天。三组匹配快照"
             f"{len(snaps['spatial'])}/{len(snaps['expected_days'])}期。"
             + ('数据齐全。' if result['data_complete'] else '以下仅列可比结果。'),
             '', 'dv关闭常规水平黏性，仅启用散度和涡度黏性，地形及湿格边界与wet一致。'
             'wet为7500 m²/s参照组，old为60000 m²/s原方案。后两者同时改变边界、地形及黏性，'
             '差异不能单独归因。缺少日报时，快照只代表对应时刻，无法恢复逐日峰值或封闭面通量。', '',
             '|试验|有效日报天数|首末日序号|快照期数|初始湿格数|初始干格正压流速(m/s)|',
             '|---|---:|---|---:|---:|---:|']
    for k, rec in result['progress'].items():
        init = rec['initial']
        initial = f"{init['wet_count']:.0f}|{init['ubar_dry']:.6g}" if init else '—|—'
        span = f"{rec['first']}–{rec['last']}" if rec['last'] is not None else '—'
        days = rec['days'] if rec['days'] is not None else '无日报'
        lines.append(f"|{k}|{days}|{span}|{len(rec['snapshot_days'])}|{initial}|")
    lines += ['', '## 共同日期的日诊断', '',
              '第0日单列，年度按年初次日至次年元旦统计。流速和海面高度RMS列为日记录峰值，'
              '动能为日均值，温盐为末个共同日的体积均值。流速单位m/s，海面高度单位m，'
              '动能单位m²/s²，温度单位°C，盐度单位PSU。', '']
    if overall['days']:
        lines += [f"{'、'.join(result['daily_cases'])}共同有效日报{overall['days']}天。", '',
                  '|时段|日序号|天数|组|最大流速|近岸最大|海面高度RMS|动能|温度|盐度|干格流速|干格正压流速|封闭面峰值|',
                  '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for rec in [overall, *result['annual']]:
            label = '总体' if rec is overall else str(midnight(rec['start_exclusive']).year)
            for k, row in rec['cases'].items():
                keys = ('umax', 'umax_coast', 'hrms', 'mean_ke', 'end_tmean', 'end_smean',
                        'u_dry', 'ubar_dry', 'closed_max')
                values = '|'.join(f'{row[x]:.7g}' for x in keys)
                lines.append(f"|{label}|{rec['first']}–{rec['last']}|{rec['days']}|{k}|{values}|")
    else:
        lines.append('暂未取得至少两组共同有效日报。')
    lines += ['', '## 快照时刻的原生网格诊断', '',
              '各组按自身湿格统计。无日报时从原生快照重算，层厚由层中心深度还原，'
              '盐度为35加1000倍盐度距平。仅比较同一时刻，不能将年末值用于推断全年极值。', '',
              '|日序号|组|最大流速|近岸最大|最大绝对海面高度|海面高度RMS|动能|温度|盐度|干格流速|干格正压流速|',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for rec in result['instantaneous']:
        for k, row in rec['cases'].items():
            if row is not None:
                keys = ('umax', 'umax_coast', 'hmax', 'hrms', 'ke', 'tmean', 'smean', 'u_dry', 'ubar_dry')
                values = '|'.join(f'{row[x]:.7g}' for x in keys)
                lines.append(f"|{rec['day']}|{k}|{values}|")
    lines += ['', '## 表层动能与格点尺度的速度变化', '',
              '表层动能按湿格面积加权。对有四个同面海洋邻点的格点，计算地理速度与四邻均值的矢量差，'
              '取面积加权RMS。该指标也会响应真实锋面，需与速度峰值和动能一同解读。', '',
              '|日序号|组|表层动能(m²/s²)|四邻残差RMS(m/s)|', '|---:|---|---:|---:|']
    for rec in result['instantaneous']:
        for k, row in rec['cases'].items():
            if row is not None and 'grid_residual_rms' in row:
                lines.append(f"|{rec['day']}|{k}|{row['surface_ke']:.7g}|{row['grid_residual_rms']:.7g}|")
    lines += ['', '## 表层流速扰动动能', '',
              '将表层速度转到地理东、北方向。各格取两分量时间总体方差之和的一半，'
              '再按本行各组和所有入选时刻共同湿点的面积加权。各快照等权，少于两次不计算。'
              '同季整年快照仅反映年际变化，首月第1、7、30日反映短期调整，两者均不能代表中尺度涡动能。', '',
              '|组别|取样|实际日序号|格数|dv(m²/s²)|wet(m²/s²)|old(m²/s²)|',
              '|---|---|---|---:|---:|---:|---:|']
    groups = [snaps, *result['pairs'].values()]
    for group in groups:
        for key, label in [('interannual', '年际'), ('first_month', '首月')]:
            rec = group[key]
            if not rec['days']:
                continue
            days = ', '.join(map(str, rec['days']))
            values = rec['ke_m2_s2'] or {}
            text = '|'.join(f'{values[k]:.7g}' if k in values else '—' for k in CASES)
            lines.append(f"|{'、'.join(group['cases'])}|{label}|{days}|{rec['points']}|{text}|")
    lines += ['', '## 与wet的面积加权RMS差', '',
              '海面高度和表层地理速度矢量均使用当天所列各组共同有效湿点。方案间差值不代表观测误差。', '',
              '|组别|日期|日序号|格数|dv海面(m)|dv流速(m/s)|old海面(m)|old流速(m/s)|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for group in groups:
        for rec in group['spatial']:
            rms = rec['rms_vs_wet']
            values = '|'.join(f'{rms[k][x]:.7g}' if k in rms else '—'
                              for k in ('dv', 'old') for x in ('ssh_m', 'velocity_m_s'))
            lines.append(f"|{'、'.join(group['cases'])}|{rec['date']}|{rec['day']}|{rec['points']}|{values}|")
    if result['issues']:
        lines += ['', '## 数据检查', ''] + ['- ' + msg for msg in result['issues'][:10]]
        if len(result['issues']) > 10:
            lines.append('- 其余记录见comparison.json。')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*CASES, 'metrics', 'out'):
        parser.add_argument('--' + key, type=Path, required=key != 'dv')
    parser.add_argument('--target-days', type=int, default=DECADE)
    args = parser.parse_args(argv)
    if not 1 <= args.target_days <= DECADE:
        parser.error(f'--target-days must be in [1, {DECADE}]')
    result = compare({k: getattr(args, k) for k in CASES}, args.metrics, args.target_days)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'comparison.json').write_text(
        json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.out / 'comparison.md').write_text(markdown(result), encoding='utf-8')


if __name__ == '__main__':
    main()

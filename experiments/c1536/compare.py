"""Common-time paired diagnostics. Positive deltas mean new minus control."""
import argparse
import csv
import json
from pathlib import Path
import sys

def read(run):
    meta = json.loads((run / "status.json").read_text())
    rows = (json.loads(row) for row in (run/"diagnostics.jsonl").read_text().splitlines())
    return meta, {row["time"]:row for row in rows}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    control,a = read(args.control)
    new,b = read(args.new)
    if (control["case"],new["case"]) != ("control","new"):
        raise ValueError("Pass the control directory followed by the new directory")
    for key in ("init_sha256","start","start_step","source","grid","dtb","dtc","gm",
                "mesh","backend","fp64","forcing","parent"):
        if control[key] != new[key]:
            raise ValueError(f"Different {key} prevents a paired comparison")
    targets = {"am_hor","use_div_visc","use_vort_visc","div_visc_r","vort_visc_r"}
    for key in control["physics"].keys() | new["physics"].keys():
        if key not in targets and control["physics"][key] != new["physics"][key]:
            raise ValueError(f"Unexpected physics difference: {key}")
    columns = ("umax","umax_coast","ubar_max","u_rms_coast","ke","surface_ke",
               "grid_residual_rms","hmax","hrms","hmin_total","tmean","smean","u_dry","closed_max")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["time","sim_days","field","control","new","new_minus_control"])
    for stamp in sorted(a.keys() & b.keys()):
        for name in ("step","sim_days","wet_count","grid_residual_count"):
            if a[stamp][name] != b[stamp][name]:
                raise ValueError(f"{stamp}: different {name}")
        for key in columns:
            x,y = a[stamp][key],b[stamp][key]
            writer.writerow([stamp,a[stamp]["sim_days"],key,x,y,y-x])

if __name__ == "__main__":
    main()

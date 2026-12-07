"""Small release-side check for invalid panel positions."""
import json
import math


def require_matplotlib_panel_alignment(fig, *, strict=True, json_out=None, exclude_axes=()):
    fig.canvas.draw()
    bounds = [list(ax.get_position().bounds) for ax in fig.axes if ax not in exclude_axes]
    ok = all(all(math.isfinite(v) for v in box)
             and box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0
             and box[0]+box[2] <= 1.00001 and box[1]+box[3] <= 1.00001 for box in bounds)
    result = {"bounds_in_figure": ok, "axes_bounds": bounds}
    if json_out is not None:
        json_out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if strict and not ok:
        raise ValueError("A plot panel lies outside the figure")
    return result

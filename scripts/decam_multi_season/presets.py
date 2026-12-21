"""Named search configurations of v17."""
from __future__ import annotations

from decam_multi_season.v17_search import V17Config

PRESETS: dict[str, V17Config] = {
    "v17_tier1_final": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
    ),
    "v17_tier1_v2_d12": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=1.2, tol_1s_only=1.0,
    ),
}

"""Shared constants and numpy helpers for the CARLA closed-loop test (scripts/carla/). No torch and no carla in here, so plan.py (torch)
and replay.py (carla client, venv) can both import it.

Scene. A parked van and a pedestrian who walks behind it, seen in the one-ball toy frame (64 x 64, 10 frames per second). The frame is a plan view
in which the van's SHADOW is the full-height strip, so the strip width is the van width. Pixel x is the lateral axis (to the right = towards the
pavement), pixel y runs along the road (the ego car drives towards +y). The pedestrian comes from the right, walks left behind the van, and at the
van centre goes on (into the ego lane) or turns back, with probability p (the toy world's branch). The toy trajectory is the SCRIPT: the CARLA walker
is moved along it, so the exact posterior mu* of the toy world stays exact. The models read the toy frame rendered from the script, not camera pixels.
"""
import numpy as np

S, R, HUD, L, KH = 64, 4.0, 6, 64, 8        # frame size, ball radius (px), HUD rows, clip length (frames), forecast horizon (frames)
DT = 0.1                                    # seconds per toy frame
M_PX = 0.2                                  # metres per pixel: the frame is 12.8 m wide, the ball (radius 4 px) is a 1.6 m wide personal-space disc; 0.5 to 1.6 px per frame = 1 to 3.2 m/s
W_PX = 30.0                                 # van (shadow strip) width in px = 6.0 m: a van parked CROSSWISE to the street, its 5.9 m long side faces the approaching car
LANE_OFF = 7.5                              # ego lane centre is this many px (1.5 m) to the left of the van's left end
BAND = 6.0                                  # half width of the conflict band in px (1.2 m) = ego half width 0.95 m + walker radius 0.25 m
V0 = 5.0                                    # ego cruise speed, m/s (18 km/h): stopping takes about the 0.8 s of the forecast horizon
TAU = .25                                   # yield iff the strongest ball mass in the band is >= TAU balls (same rule as scripts/main/analyze_drive.py)
OFF = 5                                     # release the brake after this many frames without a raised flag
PX = np.arange(S, dtype=np.float64) + .5


def x_lane(c, w_px=W_PX):
    """Lane centre column (px) for a van whose centre column is c."""
    return c - w_px / 2 - LANE_OFF


def band_cols(xl):
    """(S,) 0/1 mask of the pixel columns inside the conflict band around column xl."""
    return (np.abs(PX - xl) <= BAND).astype(np.float64)


def to_local(x, y, xl, yc):
    """Pixel (x, y) -> (u, w) in metres: u = lateral offset from the ego lane centre (to the right), w = distance along the road from the crossing line."""
    return (np.asarray(x, np.float64) - xl) * M_PX, (np.asarray(y, np.float64) - yc) * M_PX


def to_pixel(u, w, xl, yc):
    return np.asarray(u, np.float64) / M_PX + xl, np.asarray(w, np.float64) / M_PX + yc


def ego_start(t_a, front):
    """Ego centre position along the road (m, crossing line = 0) so that its front bumper reaches the line at toy frame t_a if it never brakes."""
    return -(V0 * t_a * DT + front)


def latch(flag, off=OFF):
    """Brake command per frame from the raw flags: brake as soon as a flag is raised, release after `off` quiet frames."""
    cmd = np.zeros(len(flag), bool); on = False; quiet = 0
    for t, f in enumerate(flag):
        if f: on, quiet = True, 0
        elif on:
            quiet += 1
            if quiet >= off: on = False
        cmd[t] = on
    return cmd


def lead_frames(v, u):
    """Frames between the first visible pixel of the pedestrian (centre 4.5 px past the van edge) and the ego's arrival, so that the pedestrian is in the
    conflict zone at arrival. v = speed in px per frame, u in (0,1) picks a point inside the interval in which the pedestrian is in the zone."""
    t_in = (R + .5 + LANE_OFF - BAND) / v                                    # frames until the pedestrian centre is inside the zone (its right edge is at x0 - LANE_OFF + BAND)
    t_out = (R + .5 + LANE_OFF + BAND) / v                                   # frames until it has left the zone on the left
    return t_in + u * (t_out - t_in)


def van_w(x, y, c, xl, yc, margin=0.4, half=1.05):
    """Street coordinate (m) of the van centre line. The van sits just in front of the pedestrian (towards the approaching car) for the whole time the pedestrian is behind the strip,
    so the walker never overlaps the van body even when it drifts along the street (|vy| up to .25 px/frame)."""
    x = np.asarray(x, float); u, w = to_local(x, np.asarray(y, float), xl, yc); m = np.abs(x - c) < W_PX / 2
    return float(np.min(w[m]) if m.any() else np.min(w)) - 0.25 - margin - half

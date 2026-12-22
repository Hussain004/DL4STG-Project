"""Runs in the CARLA venv.   python find_spot.py MAP OUT.json [--port 2000] [--top 5]
Looks for a straight driving lane with room for the scene of scene.py: 50 m straight before the crossing line and 12 m after it, no junction, and no static
object (building, pole, tree, fence, parked car) within 13 m to the right of the lane centre, 3 m to the left, or on the ego's path. Writes the best spot
(the lane centre at the crossing line: map, x, y, z, yaw) as JSON. Works with the server started with -nullrhi (ray casts use the collision meshes)."""
import sys, json, math, argparse
import numpy as np
import carla

ap = argparse.ArgumentParser(); ap.add_argument('map'); ap.add_argument('out'); ap.add_argument('--port', type=int, default=2000); ap.add_argument('--top', type=int, default=5); ap.add_argument('--pick', type=int, default=0, help='write the k-th best candidate instead of the best'); ap.add_argument('--max-hits', type=int, default=0, help='accept a spot with up to this many static hits (the numbers use the script geometry, so this only matters for the video)')
a = ap.parse_args()
client = carla.Client('127.0.0.1', a.port); client.set_timeout(180)
world = client.load_world(a.map); m = world.get_map()
wps = [w for w in m.generate_waypoints(3.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
print(a.map, 'driving waypoints', len(wps), flush=True)


def straight(wp, back=50., fwd=12.):
    yaw = wp.transform.rotation.yaw; loc = wp.transform.location
    for d, f in ((fwd, wp.next), (back, wp.previous)):
        try: q = f(d)
        except Exception: return False
        if not q or q[0].is_junction: return False
        dx, dy = q[0].transform.location.x - loc.x, q[0].transform.location.y - loc.y
        ang = math.degrees(math.atan2(dy, dx)); ang = ang if f == wp.next else ang + 180.
        if abs((ang - yaw + 180) % 360 - 180) > .6 or abs(math.hypot(dx, dy) - d) > .6: return False
    return True


def hits(wp):
    """Number of static objects found by horizontal ray casts around the scene."""
    t = wp.transform; th = math.radians(t.rotation.yaw); fwd = np.array([math.cos(th), math.sin(th)]); rgt = np.array([-math.sin(th), math.cos(th)])
    o = np.array([t.location.x, t.location.y]); z = t.location.z + 1.0; n = 0; bad = []
    def ray(p0, p1):
        r = world.cast_ray(carla.Location(x=float(p0[0]), y=float(p0[1]), z=z), carla.Location(x=float(p1[0]), y=float(p1[1]), z=z))
        return [h for h in r if h.label not in (carla.CityObjectLabel.Roads, carla.CityObjectLabel.RoadLines, carla.CityObjectLabel.Ground, carla.CityObjectLabel.Terrain)]
    for w in (-6., -3., 0., 3., 6.):                                     # across the scene, right (towards the pavement) 13 m and left 3 m
        h = ray(o + fwd * w - rgt * 3, o + fwd * w + rgt * 13); n += len(h); bad += [str(x.label) for x in h]
    for u in (-1., 0., 1.):                                              # along the ego's path
        h = ray(o + rgt * u - fwd * 55, o + rgt * u + fwd * 12); n += len(h); bad += [str(x.label) for x in h]
    return n, sorted(set(bad))


cand = []; last = []
for wp in wps[::3]:
    l = wp.transform.location
    if any(math.hypot(l.x - p[0], l.y - p[1]) < 20 for p in last): continue
    if not straight(wp): continue
    n, bad = hits(wp); last.append((l.x, l.y)); cand.append((n, wp, bad))
    print(f'  candidate ({l.x:.1f}, {l.y:.1f}) yaw {wp.transform.rotation.yaw:.1f} lane width {wp.lane_width:.1f}: {n} static hits {bad}', flush=True)
cand.sort(key=lambda c: c[0]); print('best', [(c[0], round(c[1].transform.location.x, 1), round(c[1].transform.location.y, 1)) for c in cand[:a.top]])
if len(cand) > a.pick and cand[a.pick][0] <= a.max_hits:
    t = cand[a.pick][1].transform; json.dump(dict(map=a.map, x=t.location.x, y=t.location.y, z=t.location.z, yaw=t.rotation.yaw, lane_width=cand[a.pick][1].lane_width), open(a.out, 'w'), indent=1); print('wrote', a.out)
else:
    print(f'no clear spot with at most {a.max_hits} static hits in this map'); sys.exit(2)

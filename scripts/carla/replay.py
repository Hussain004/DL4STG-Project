"""Stage 2 of the CARLA closed-loop test. Runs in the CARLA venv (numpy + carla, no torch).

    python replay.py SPOT.json PLAN.npz OUT.npz [--port 2000] [--n 100] [--planners never,vis,mu,true,s_gruc_s0,...] [--dt 0.05] [--tau 0.25] [--p 0.5]
    --tau sets the yield threshold of every planner (the threshold sweep); --p keeps only the episodes with that p (row 'ep' stays the index in PLAN.npz)
    python replay.py SPOT.json calib                         brake test: stopping distance and deceleration from the cruise speed, cruise hold, lane keeping

For every episode of PLAN.npz (from plan.py) and every planner, the CARLA world is set up as in scene.py: a van parked crosswise, the ego car cruising at V0 towards a
crossing line, and a walker that is moved along the toy script (set_transform on every tick; positions are the script, so the posterior mu* of the toy world is exact).
The planner is the yield rule score >= TAU on the per-frame band score of PLAN.npz, with the brake latch of scene.py. The ego car brakes with VehicleControl(brake=1)
and otherwise holds V0 with a P controller. Collision is geometric (ego box against a 0.25 m walker circle) and CARLA's collision sensor is logged beside it.
Runs that give the same brake command timeline for the same episode are run once.
Output columns (per episode, planner): see COLS below."""
import sys, os, json, math, time, hashlib, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as sc

COLS = ['ep', 'planner_idx', 'collided', 'v_impact', 'min_gap', 't_pass', 'peak_decel', 'v_min', 'stopped', 'sensor_hit', 'max_dev_px', 'braked_frames']
WALKER_R = 0.25


def spot_frame(spot):
    th = math.radians(spot['yaw']); fwd = np.array([math.cos(th), math.sin(th)]); right = np.array([-math.sin(th), math.cos(th)])
    return np.array([spot['x'], spot['y']]), fwd, right


def world_xy(spot, u, w):
    o, fwd, right = spot_frame(spot)
    return o[0] + fwd[0] * w + right[0] * u, o[1] + fwd[1] * w + right[1] * u


class Cruise:
    """PI speed hold. The P-only controller of the first calibration settled at 4.4 m/s against a 5.0 target, which would have shifted the arrival time of the car by 12%."""
    def __init__(self, spot): self.t0 = spot.get('thr0', .55); self.i = 0.

    def __call__(self, v, dt):
        e = sc.V0 - v
        if abs(e) < 1.: self.i = float(np.clip(self.i + .6 * e * dt, -.3, .3))                 # integrate only near the target: no wind-up while the car climbs back from a stop
        return float(np.clip(self.t0 + .8 * e + self.i, 0., .7))     # cap: a car released from a stop does not floor it


class Runner:
    def __init__(self, spot, port=2000, dt=0.05, render=False, host='127.0.0.1'):
        import carla
        self.carla = carla; self.spot = spot; self.dt = dt
        self.client = carla.Client(host, port); self.client.set_timeout(120)
        self.world = self.client.load_world(spot['map']) if self.client.get_world().get_map().name.split('/')[-1] != spot['map'] else self.client.get_world()
        st = self.world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = dt; st.no_rendering_mode = not render
        st.max_substep_delta_time = 0.01; st.max_substeps = int(math.ceil(dt / 0.01)); self.world.apply_settings(st)
        bl = self.world.get_blueprint_library()
        self.bp_ego = bl.filter(spot.get('ego', 'vehicle.audi.a2'))[0] if bl.filter(spot.get('ego', 'vehicle.audi.a2')) else bl.filter('vehicle.tesla.model3')[0]
        self.bp_van = bl.filter(spot.get('van', 'vehicle.mercedes.sprinter'))[0]
        self.bp_ped = bl.filter(os.environ.get('PED', 'walker.pedestrian.0001'))[0]                                # PED changes only the look (videos); geometry uses the 0.25 m disc
        if self.bp_ego.has_attribute('color'): self.bp_ego.set_attribute('color', '30,60,160')
        if self.bp_ped.has_attribute('is_invincible'): self.bp_ped.set_attribute('is_invincible', 'false')
        self.bp_col = bl.find('sensor.other.collision')
        o = world_xy(spot, 0., -20.); tmp = self.world.spawn_actor(self.bp_ego, carla.Transform(carla.Location(x=float(o[0]), y=float(o[1]), z=spot['z'] + .5), carla.Rotation(yaw=float(spot['yaw']))))
        self.ext = tmp.bounding_box.extent; self.cx = tmp.bounding_box.location.x; tmp.destroy(); self.world.tick()
        print(f'ego {self.bp_ego.id}: half length {self.ext.x:.2f} m (box centre {self.cx:+.2f} m from the origin), half width {self.ext.y:.2f} m (band assumes {sc.BAND * sc.M_PX - WALKER_R:.2f} m)', flush=True)

    # ---- one run
    def run(self, ep, cmd, video=None):
        """ep: dict with x, y (L,), c, t_a; cmd (L,) bool brake command per toy frame. Returns a dict of metrics."""
        carla = self.carla; world = self.world; spot = self.spot; dt = self.dt
        x, y = np.asarray(ep['x'], float), np.asarray(ep['y'], float); xl = sc.x_lane(ep['c']); ta = int(ep['t_a']); yc = float(np.interp(ta, np.arange(sc.L), y))
        z0 = spot['z']
        def tf(xy, yaw, dz=0.): return carla.Transform(carla.Location(x=float(xy[0]), y=float(xy[1]), z=z0 + dz), carla.Rotation(yaw=float(yaw)))
        actors = []
        def put(bp, T):                                                                                               # spawn 30 m up and teleport: spawn_actor refuses a spot that touches a static mesh
            a_ = world.spawn_actor(bp, carla.Transform(carla.Location(x=T.location.x, y=T.location.y, z=T.location.z + 30.), T.rotation)); a_.set_transform(T); return a_
        try:
            u_van = (ep['c'] - xl) * sc.M_PX; van = put(self.bp_van, tf(world_xy(spot, u_van, sc.van_w(x, y, ep['c'], xl, yc)), spot['yaw'] + 90., 0.1)); van.set_simulate_physics(False); actors.append(van)
            ped = put(self.bp_ped, tf(world_xy(spot, *sc.to_local(x[0], y[0], xl, yc)), spot['yaw'], 1.0)); actors.append(ped)
            ext = self.ext; w_start = sc.ego_start(ta, ext.x + self.cx)
            ego = put(self.bp_ego, tf(world_xy(spot, 0., w_start), spot['yaw'], 0.3)); actors.append(ego)
            world.tick(); self.cur = dict(ego=ego, ped=ped, van=van)
            _, fwd, right = spot_frame(spot)
            ego.set_target_velocity(carla.Vector3D(float(fwd[0] * sc.V0), float(fwd[1] * sc.V0), 0.))
            hits = []; col = world.spawn_actor(self.bp_col, carla.Transform(), attach_to=ego); actors.append(col)
            col.listen(lambda e: hits.append((e.frame, e.other_actor.type_id)))
            n_steps = int(round(((sc.L - 1) * sc.DT + 4.0) / dt)); rec = np.zeros((n_steps, 6))                  # t, w_ego, u_ego, v, w_ped, u_ped
            cruise = Cruise(spot); braked_once = False; dev = 0.; collided = False; v_imp = np.nan; t_pass = np.nan; min_gap = np.inf
            for k in range(n_steps):
                tau = k * dt; f = tau / sc.DT; fi = min(f, sc.L - 1)
                px, py = np.interp(fi, np.arange(sc.L), x), np.interp(fi, np.arange(sc.L), y)
                u, w = sc.to_local(px, py, xl, yc); pxy = world_xy(spot, u, w)
                f2 = min(f + 1e-3, sc.L - 1); u2, w2 = sc.to_local(np.interp(f2, np.arange(sc.L), x), np.interp(f2, np.arange(sc.L), y), xl, yc)
                dv = np.array(world_xy(spot, u2, w2)) - np.array(pxy); yaw = math.degrees(math.atan2(dv[1], dv[0])) if np.hypot(*dv) > 1e-9 else spot['yaw']
                frozen = video is not None and collided                                                                   # video only: after the hit the walker is left to the physics (the script would push him through the car)
                if not frozen: ped.set_transform(tf(pxy, yaw, 1.0))
                if video is not None and hasattr(video, 'pre'): video.pre(k, tau, ped, (u, w), np.zeros(2) if frozen else dv, f)
                brake = bool(cmd[min(int(f), sc.L - 1)])
                vel = ego.get_velocity(); v = float(vel.x * fwd[0] + vel.y * fwd[1])
                if brake: ctl = carla.VehicleControl(throttle=0., brake=1., steer=0.); cruise.i = 0.; braked_once = True
                elif not braked_once: ego.set_target_velocity(carla.Vector3D(float(fwd[0] * sc.V0), float(fwd[1] * sc.V0), 0.)); ctl = carla.VehicleControl(throttle=spot.get('thr0', .55), brake=0., steer=0.)     # cruise control: exact V0 until the first brake
                else: ctl = carla.VehicleControl(throttle=cruise(v, dt), brake=0., steer=0.)                # re-accelerate after a release
                ego.apply_control(ctl)
                world.tick()
                et = ego.get_transform().location; pl = ped.get_transform().location; vel = ego.get_velocity()
                rel_e = np.array([et.x, et.y]) - spot_frame(spot)[0]; rel_p = np.array([pl.x, pl.y]) - spot_frame(spot)[0]
                we, ue = rel_e @ fwd, rel_e @ right; v = float(vel.x * fwd[0] + vel.y * fwd[1])
                fn = min(f + dt / sc.DT, sc.L - 1); un, wn = sc.to_local(np.interp(fn, np.arange(sc.L), x), np.interp(fn, np.arange(sc.L), y), xl, yc)      # the script at the end of this tick
                animate = video is not None and getattr(video, 'animate', False)
                ur, wr_ = (un, wn) if animate else (u, w)                                                                  # a walker with no control stays where it was put (the script at the start of the tick)
                dev = max(dev, float(np.hypot(rel_p @ right - ur, rel_p @ fwd - wr_)) / sc.M_PX)                          # CARLA readback against the script, in px
                rec[k] = (tau + dt, we, ue, v, wn, un)
                wp, up = wn, un                                                                                            # geometry uses the script position (exact), not the readback
                wc = we + self.cx; gx = max(abs(wp - wc) - ext.x, 0.); gy = max(abs(up - ue) - ext.y, 0.); gap = math.hypot(gx, gy) - WALKER_R
                min_gap = min(min_gap, gap)
                if gap <= 0 and not collided:
                    collided, v_imp = True, v
                    if video is not None: video.t_hit = tau + dt
                if np.isnan(t_pass) and wc + ext.x >= wp: t_pass = tau + dt
                if video is not None and hasattr(video, 'post'): video.post(k, tau + dt, ego, ped, ctl)
            col.stop()
        finally:
            if video is not None and hasattr(video, 'close'): video.close()
            for a in reversed(actors):
                try: a.destroy()
                except Exception: pass
            world.tick()
        v = rec[:, 3]; a = -np.diff(v) / dt; a = np.convolve(a, np.ones(2) / 2, 'valid') if len(a) > 2 else a
        i_end = len(v) if np.isnan(t_pass) else int(round(t_pass / dt))
        return dict(collided=int(collided), v_impact=v_imp, min_gap=min_gap, t_pass=t_pass, peak_decel=float(a.max()) if len(a) else 0., v_min=float(v[:i_end].min()),
                    stopped=int(v[:i_end].min() < .5), sensor_hit=int(any('walker' in o for _, o in hits)), max_dev_px=dev, braked_frames=int(np.sum(cmd[:sc.L])), rec=rec)

    def close(self):
        st = self.world.get_settings(); st.synchronous_mode = False; st.fixed_delta_seconds = None; st.no_rendering_mode = False; self.world.apply_settings(st)


def commands(plan, names, tau=sc.TAU):
    """(N, P, L) brake command timelines for the planners `names` ('never' = never brakes)."""
    out = np.zeros((len(plan['p']), len(names), sc.L), bool)
    for j, nm in enumerate(names):
        if nm == 'never': continue
        s = plan[nm]
        for i in range(len(s)): out[i, j] = sc.latch(s[i] >= tau)
    return out


def combined(plan, names):
    """Model and oracle planners also look at the frame itself: score = max(vis, forecast score). 'vis' alone is the car that only looks."""
    for nm in names:
        if nm not in ('never', 'vis') and not nm.startswith('c_'): plan['c_' + nm] = np.maximum(plan['vis'], plan[nm])
    return plan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('spot'); ap.add_argument('plan'); ap.add_argument('out', nargs='?'); ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--planners', default=''); ap.add_argument('--dt', type=float, default=0.05)
    ap.add_argument('--tau', type=float, default=sc.TAU); ap.add_argument('--p', type=float, default=None)
    a = ap.parse_args(); spot = json.load(open(a.spot))
    if a.plan == 'calib': return calib(spot, a)
    plan = dict(np.load(a.plan)); names = a.planners.split(',') if a.planners else ['never', 'vis', 'mu', 'true'] + sorted(k for k in plan if k.startswith('s_'))
    plan = combined(plan, names); eff = [nm if nm in ('never', 'vis') else 'c_' + nm for nm in names]
    cmds = commands(plan, eff, a.tau); N = len(plan['p']) if not a.n else min(a.n, len(plan['p']))
    idx = [i for i in range(N) if a.p is None or np.isclose(plan['p'][i], a.p)]
    run = Runner(spot, a.port, a.dt); rows, cache, t0 = [], {}, time.time(); recs = {}
    for n_, i in enumerate(idx):
        ep = dict(x=plan['x'][i], y=plan['y'][i], c=float(plan['c'][i]), t_a=int(plan['t_a'][i]))
        for j, nm in enumerate(names):
            key = (i, hashlib.md5(cmds[i, j].tobytes()).hexdigest())
            if key not in cache: cache[key] = run.run(ep, cmds[i, j]); recs[(i, j)] = cache[key].pop('rec')
            r = cache[key]; rows.append([i, j] + [r[c] for c in COLS[2:]])
        if n_ % 5 == 0: print(f'episode {n_ + 1}/{len(idx)}  runs {len(cache)}  {time.time() - t0:.0f} s', flush=True)
    rows = np.array(rows, float); np.savez(a.out, rows=rows, planners=np.array(names), cols=np.array(COLS), p=plan['p'][:N], go=plan['go'][:N], t1=plan['t1'][:N], t_a=plan['t_a'][:N], T=plan['T'][:N], tau=a.tau)
    print('saved', a.out, rows.shape); run.close()


def calib(spot, a):
    """Brake test and cruise hold: how fast does the car stop from V0, does the P controller hold V0, does it keep the lane."""
    carla = None; run = Runner(spot, a.port, a.dt); carla = run.carla; world = run.world; _, fwd, right = spot_frame(spot)
    def tf(w, u=0.): xy = world_xy(spot, u, w); return carla.Transform(carla.Location(x=float(xy[0]), y=float(xy[1]), z=spot['z'] + .3), carla.Rotation(yaw=float(spot['yaw'])))
    for mode in ('cruise', 'brake@2s', 'brake@3.5s'):
        ego = world.spawn_actor(run.bp_ego, tf(-60.)); world.tick(); ego.set_target_velocity(carla.Vector3D(float(fwd[0] * sc.V0), float(fwd[1] * sc.V0), 0.)); out = []
        t_b = {'cruise': 1e9, 'brake@2s': 2.0, 'brake@3.5s': 3.5}[mode]; cruise = Cruise(spot)
        for k in range(int(8 / a.dt)):
            tau = k * a.dt; vel = ego.get_velocity(); v = float(vel.x * fwd[0] + vel.y * fwd[1])
            ctl = carla.VehicleControl(throttle=0., brake=1.) if tau >= t_b else carla.VehicleControl(throttle=spot.get('thr0', .55))
            if tau < t_b: ego.set_target_velocity(carla.Vector3D(float(fwd[0] * sc.V0), float(fwd[1] * sc.V0), 0.))
            ego.apply_control(ctl); world.tick(); l = ego.get_transform().location; rel = np.array([l.x, l.y]) - spot_frame(spot)[0]; out.append((tau, rel @ fwd, rel @ right, v))
        out = np.array(out); ego.destroy(); world.tick()
        if mode == 'cruise': print(f'cruise: speed at 1 s {out[int(1/a.dt),3]:.2f}, 4 s {out[int(4/a.dt),3]:.2f}, 7 s {out[-1,3]:.2f} m/s (target {sc.V0}); lateral drift after 7 s {out[-1,2]:+.2f} m; position behind the ideal V0*t: max {np.max(sc.V0 * (out[:, 0] + a.dt) - (out[:, 1] - out[0, 1])):.2f} m, at 4.5 s {sc.V0 * 4.5 - (out[int(4.5 / a.dt), 1] - out[0, 1]):.2f} m')
        else:
            i0 = int(t_b / a.dt); v0 = out[i0, 3]; stop = np.nonzero(out[i0:, 3] < .05)[0]; ts = stop[0] * a.dt if len(stop) else float('nan')
            print(f'{mode}: speed at brake {v0:.2f}, stops in {ts:.2f} s over {out[i0 + (stop[0] if len(stop) else 0), 1] - out[i0, 1]:.2f} m, mean decel {v0 / ts:.2f} m/s2, speed after 0.3 s {out[i0 + int(.3 / a.dt), 3]:.2f}, 0.5 s {out[i0 + int(.5 / a.dt), 3]:.2f}')
    run.close()


if __name__ == '__main__':
    main()

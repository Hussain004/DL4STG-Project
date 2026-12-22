"""Video recorder for replay.py (needs the server in render mode, so only when the GPU is free).   Used as  Runner(spot, port, dt=1/60, render=True).run(ep, cmd, video=Recorder(runner, 'out/name'))
Two cameras (driver 1920 x 1080, top 1280 x 720): the driver's view from the hood of the ego car (shows the real occlusion) and a fixed top view (shows what the driver cannot see). Each stream goes to its own
ffmpeg process at 60 frames per second (sync mode with a fixed step of 1/60 s, so one tick = one video frame). A small npz with the per-tick state (ego, pedestrian, speed, brake)
is saved next to the videos for the overlay that compose.py draws."""
import os, subprocess, queue, math
import numpy as np
import scene as sc

SIZE, FPS = {'driver': (1920, 1080), 'top': (1280, 720)}, 60          # compose.py scales both down into the 2560 x 1440 frame


class Recorder:
    animate = True
    t_hit = np.nan                                                                        # set by replay.py at the first contact

    def __init__(self, runner, prefix):
        self.r, self.prefix = runner, prefix; os.makedirs(os.path.dirname(prefix) or '.', exist_ok=True)
        assert abs(runner.dt - 1 / FPS) < 1e-9, 'record with dt = 1/60 so that one tick is one video frame'
        self.cams, self.q, self.ff, self.state = {}, {}, {}, []

    def _attach(self):
        import carla; r = self.r; world = r.world; bl = world.get_blueprint_library()
        o = np.array([r.spot['x'], r.spot['y']]); th = math.radians(r.spot['yaw']); fwd = np.array([math.cos(th), math.sin(th)]); right = np.array([-math.sin(th), math.cos(th)])
        top = o + right * 3.0 + fwd * 0.0
        defs = {'driver': (carla.Transform(carla.Location(x=0.9, z=1.55), carla.Rotation(pitch=-3)), self.r.cur['ego'], 100),
                'top': (carla.Transform(carla.Location(x=float(top[0]), y=float(top[1]), z=r.spot['z'] + 24.), carla.Rotation(pitch=-90, yaw=r.spot['yaw'])), None, 60)}
        for name, (tf, parent, fov) in defs.items():
            b = bl.find('sensor.camera.rgb'); W, H = SIZE[name]; [b.set_attribute(k, str(v)) for k, v in (('image_size_x', W), ('image_size_y', H), ('fov', fov), ('sensor_tick', 0.0))]
            cam = world.spawn_actor(b, tf, attach_to=parent) if parent is not None else world.spawn_actor(b, tf)
            qq = queue.Queue(); cam.listen(qq.put); self.cams[name], self.q[name] = cam, qq
            self.ff[name] = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
                                              '-preset', 'fast', '-crf', '10', '-pix_fmt', 'yuv420p', f'{self.prefix}_{name}.mp4'], stdin=subprocess.PIPE)
        self.r.extra_actors = list(self.cams.values())

    def pre(self, k, tau, ped, uw, dv, f):
        import carla
        if k == 0: self._attach()
        sp = float(np.hypot(*dv)) * 1e4                                                    # dv is the displacement over 1e-3 toy frames = 1e-4 s
        if sp > 1e-3: ped.apply_control(carla.WalkerControl(direction=carla.Vector3D(float(dv[0] / np.hypot(*dv)), float(dv[1] / np.hypot(*dv)), 0.), speed=min(sp, 4.)))
        else: ped.apply_control(carla.WalkerControl(direction=carla.Vector3D(1., 0., 0.), speed=0.))

    def post(self, k, t, ego, ped, ctl):
        for name, qq in self.q.items():
            img = qq.get(timeout=10); self.ff[name].stdin.write(bytes(img.raw_data))
        vel = ego.get_velocity(); self.state.append((t, ego.get_transform().location.x, ego.get_transform().location.y, math.hypot(vel.x, vel.y), float(ctl.brake)))

    def close(self):
        for c in self.cams.values():
            try: c.stop(); c.destroy()
            except Exception: pass
        for p in self.ff.values(): p.stdin.close(); p.wait()
        np.savez(f'{self.prefix}_state.npz', state=np.array(self.state), t_hit=self.t_hit)

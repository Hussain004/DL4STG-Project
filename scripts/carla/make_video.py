"""python3 make_video.py SPOT PLAN EP PLANNER OUT_PREFIX [--port 2000]      (in the CARLA venv; the server must run in render mode: serve.sh render)
Runs episode EP of PLAN with the brake commands of PLANNER at 60 Hz and records the driver camera and the top camera:  OUT_PREFIX_driver.mp4, OUT_PREFIX_top.mp4, OUT_PREFIX_state.npz.
compose.py then builds the 1080p video. PLANNER is 'never', 'vis' or a plan key such as mu, s_gruc_s0, s_t8c_s0."""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import Runner, combined, commands
from video import Recorder


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('spot'); ap.add_argument('plan'); ap.add_argument('ep', type=int); ap.add_argument('planner'); ap.add_argument('prefix'); ap.add_argument('--port', type=int, default=2000)
    a = ap.parse_args(); spot = json.load(open(a.spot)); plan = combined(dict(np.load(a.plan)), [a.planner]); eff = a.planner if a.planner in ('never', 'vis') else 'c_' + a.planner
    i = a.ep; cmd = commands(plan, [eff])[i, 0]; ep = dict(x=plan['x'][i], y=plan['y'][i], c=float(plan['c'][i]), t_a=int(plan['t_a'][i]))
    run = Runner(spot, a.port, 1 / 60, render=True); r = run.run(ep, cmd, video=Recorder(run, a.prefix)); r.pop('rec', None)
    print(a.planner, 'episode', i, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}); run.close()


if __name__ == '__main__':
    main()

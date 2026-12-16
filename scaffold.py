"""
openpilot 1.0 from Scratch in PyTorch: A Small Driving Policy, End to End scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""openpilot 1.0 at small scale on CPU: a driving policy from recorded drives to post-training and distillation.

Story: record drives of a simulated expert with noisy GNSS and accelerometer readings; recover each path with a Kalman
filter and smoother and read the plan labels off it; pre-train a large policy (a few tokens per frame) by imitation;
train a small policy (one pooled token per frame) with the labels and the large model's predictions; post-train the
large policy with TD3 in the simulator, its action head only, with the reward against a forecast 0.6 s old and the
smoothness penalty; distill once more into the small policy on cached simulation windows with a penalty on its weight
change; then drive every policy on unseen roads and score it with the reset-adjusted lateral error. This is a small
version for learning: the world, the sizes and the schedules are this project's own, and the closing section says which
of the model card's reported effects showed up in this run and which did not.
"""
import math
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


DT = 0.2                    # s between frames: the policy sees 5 frames a second
SUBSTEPS = 4                # physics substeps per frame
N_FRAMES = 10               # frames the policy reads: the last 2 s
H, W = 16, 32               # one frame: 16 rows (sideways, +3.75 m to -3.75 m) x 32 columns (1.5 m to 48 m ahead)
ROW_Y = 3.75 - 0.5 * torch.arange(H, dtype=torch.float32)       # m left of the car, per image row
COL_D = 1.5 + 1.5 * torch.arange(W, dtype=torch.float32)        # m ahead along the road, per image column
LANE_D = (0.0, 8.0, 16.0, 24.0, 32.0, 40.0)                     # m ahead where the lane lines are labelled
HALF_LANE_WIDTH = 1.85      # m from the lane centre to each painted line
RESET_AT = 1.0              # m from the lane centre: past this a wheel is on the line and the drive is reset
ROAD_LEN = 1200             # m of road, one point a metre
A_COMFORT = 1.5             # m/s^2: the expert slows down so bends ahead stay under this lateral acceleration
GNSS_STD, ACCEL_STD = 0.8, 0.1   # m and m/s^2: sensor noise of the recorded drives


def make_roads(n, generator=None):
    """n random roads. Curvature (1/m) at every metre is a sum of slow bends with a few straights; every road has
    its own cruise speed, its own steering and acceleration lag (the car's physics), its own painted lines (a line
    is missing on some roads) and its own road texture. Returns a dict of tensors with n rows."""
    g = generator
    s = torch.arange(ROAD_LEN, dtype=torch.float32)
    k = torch.zeros(n, ROAD_LEN)
    for _ in range(4):
        wavelength = 150.0 + 450.0 * torch.rand(n, 1, generator=g)
        k = k + (0.3 + 0.7 * torch.rand(n, 1, generator=g)) * torch.sin(
            2 * math.pi * s / wavelength + 2 * math.pi * torch.rand(n, 1, generator=g))
    for _ in range(2):
        centre = ROAD_LEN * torch.rand(n, 1, generator=g)
        k = k * (1 - 0.95 * torch.exp(-((s - centre) / 60.0) ** 2))
    k_max = 0.002 + 0.010 * torch.rand(n, 1, generator=g)
    k = k / k.abs().amax(1, keepdim=True) * k_max
    theta = torch.cumsum(k, 1) - k[:, :1]
    X = torch.cumsum(torch.cos(theta), 1) - 1.0
    Y = torch.cumsum(torch.sin(theta), 1) - torch.sin(theta[:, :1])
    missing = torch.rand(n, generator=g)
    paint = torch.ones(n, 2)
    paint[missing < 0.12, 0] = 0.0                       # no left line
    paint[(missing >= 0.12) & (missing < 0.24), 1] = 0.0  # no right line
    ahead = torch.stack([k.abs().roll(-j, 1) for j in range(0, 41, 4)], 0).amax(0)
    return {"k": k, "theta": theta, "X": X, "Y": Y,
            "v_cruise": 14.0 + 8.0 * torch.rand(n, generator=g),
            "tau_s": 0.15 + 0.3 * torch.rand(n, generator=g),
            "tau_a": 0.3 + 0.4 * torch.rand(n, generator=g),
            "paint": paint, "phase": 2 * math.pi * torch.rand(n, 3, generator=g),
            "k_ahead": ahead}


def road_at(roads, key, s):
    """roads[key] read at arc length s (n,) or (n, m), with linear interpolation between the metre points."""
    table = roads[key]
    s = s.clamp(0.0, ROAD_LEN - 1.001)
    i = s.floor().long()
    f = s - i
    flat = s.dim() == 1
    if flat:
        i, f = i[:, None], f[:, None]
    a = table.gather(1, i)
    b = table.gather(1, i + 1)
    out = a + (b - a) * f
    return out[:, 0] if flat else out


def start_state(roads, generator=None, offset_std=0.3):
    """Every car at the start of its road, near the lane centre, at its road's target speed."""
    n = roads["k"].shape[0]
    zero = torch.zeros(n)
    state = {"s": zero.clone(), "e": offset_std * torch.randn(n, generator=generator),
             "psi": 0.02 * torch.randn(n, generator=generator), "kappa": roads["k"][:, 0].clone(), "a": zero.clone()}
    state["v"] = target_speed(roads, state)
    return state


def target_speed(roads, state):
    """The speed the expert wants: the road's cruise speed, lower before a bend so lateral acceleration stays under
    A_COMFORT."""
    k_ahead = road_at(roads, "k_ahead", state["s"])
    return torch.minimum(roads["v_cruise"], (A_COMFORT / k_ahead.clamp_min(1e-6)).sqrt())


def expert_command(roads, state, e_target=None):
    """The expert driver: curvature and forward acceleration commands from the true state (it sees the road)."""
    v = state["v"].clamp_min(3.0)
    preview = road_at(roads, "k", state["s"] + v * roads["tau_s"])
    e_err = state["e"] - (0.0 if e_target is None else e_target)
    w, zeta = 0.8, 0.8
    kappa_cmd = preview - (w * w / (v * v)) * e_err - (2 * zeta * w / v) * state["psi"]
    a_cmd = (0.6 * (target_speed(roads, state) - state["v"])).clamp(-2.5, 1.5)
    return kappa_cmd, a_cmd


def world_step(roads, state, kappa_cmd, a_cmd):
    """One frame (DT) of the car's physics: the curvature and the acceleration follow their commands with each
    road's lags, the car moves in the road's frame. Returns the new state (the input is not changed)."""
    kappa_cmd = kappa_cmd.clamp(-0.05, 0.05)
    a_cmd = a_cmd.clamp(-4.0, 3.0)
    st = dict(state)
    h = DT / SUBSTEPS
    for _ in range(SUBSTEPS):
        st["kappa"] = st["kappa"] + (kappa_cmd - st["kappa"]) * (h / roads["tau_s"])
        st["a"] = st["a"] + (a_cmd - st["a"]) * (h / roads["tau_a"])
        v = st["v"]
        k_road = road_at(roads, "k", st["s"])
        st["psi"] = st["psi"] + h * v * (st["kappa"] - k_road)
        st["e"] = st["e"] + h * v * torch.sin(st["psi"])
        st["s"] = st["s"] + h * v * torch.cos(st["psi"])
        st["v"] = (v + h * st["a"]).clamp_min(1.0)
    return st


def accel_of(state):
    """The car's actual lateral and forward acceleration (m/s^2)."""
    return state["v"] ** 2 * state["kappa"], state["a"]


def reset_lane(roads, state):
    """Cars more than RESET_AT from the lane centre go back to the centre, pointing down the road.
    Returns (new state, bool tensor of the cars that were reset)."""
    out = state["e"].abs() > RESET_AT
    st = dict(state)
    st["e"] = torch.where(out, torch.zeros_like(st["e"]), st["e"])
    st["psi"] = torch.where(out, torch.zeros_like(st["psi"]), st["psi"])
    st["kappa"] = torch.where(out, road_at(roads, "k", st["s"]), st["kappa"])
    return st, out


def expert_forecast(roads, state, horizon=0.6):
    """The reference plan: where the expert, taking over now, would have the car's lateral and forward
    acceleration `horizon` seconds from now. It plays the role of the world model's forecast."""
    st = dict(state)
    for _ in range(int(round(horizon / DT))):
        kappa_cmd, a_cmd = expert_command(roads, st)
        st = world_step(roads, st, kappa_cmd, a_cmd)
    return accel_of(st)


def lane_geometry(roads, state, d):
    """Sideways position (m, left positive) of the left and right painted lines in the car's own frame, at the
    distances d (m, along the road) ahead. Returns (n, 2, len(d))."""
    s = state["s"]
    sd = s[:, None] + d[None, :]
    th0 = road_at(roads, "theta", s)
    xc = road_at(roads, "X", s) - state["e"] * torch.sin(th0)
    yc = road_at(roads, "Y", s) + state["e"] * torch.cos(th0)
    thc = th0 + state["psi"]
    th = road_at(roads, "theta", sd)
    X, Y = road_at(roads, "X", sd), road_at(roads, "Y", sd)
    lines = []
    for b in (HALF_LANE_WIDTH, -HALF_LANE_WIDTH):
        dx = X - b * torch.sin(th) - xc[:, None]
        dy = Y + b * torch.cos(th) - yc[:, None]
        lines.append(-dx * torch.sin(thc)[:, None] + dy * torch.cos(thc)[:, None])
    return torch.stack(lines, 1)


def render(roads, state, generator=None, noise=0.08):
    """The camera frame, seen from above: (n, 1, H, W), values in [-1, 1]. Rows run from 3.75 m left of the car to
    3.75 m right, columns from 1.5 m to 48 m ahead. The left line is dashed, the right line solid; the road surface
    has a faint texture, so its motion shows the car's speed."""
    y = lane_geometry(roads, state, COL_D)                                    # (n, 2, W)
    pos = state["s"][:, None] + COL_D[None, :]
    dash = (0.5 + 1.5 * torch.sin(2 * math.pi * pos / 10.0)).clamp(0.0, 1.0)
    strength = roads["paint"][:, :, None] * torch.stack([dash, torch.ones_like(dash)], 1)
    lines = (strength[:, :, None, :] * torch.exp(-((ROW_Y[None, None, :, None] - y[:, :, None, :]) / 0.3) ** 2)).sum(1)
    texture = sum(torch.sin(2 * math.pi * pos / lam + roads["phase"][:, j:j + 1])
                  for j, lam in enumerate((9.1, 13.7, 21.3))) * 0.15
    img = -0.6 + texture[:, None, :] + 1.4 * lines
    if noise:
        img = img + noise * torch.randn(img.shape, generator=generator)
    return img.clamp(-1.0, 1.0)[:, None]


def world_pose(roads, state):
    """The car's position (m) and heading (rad) in the world frame."""
    th0 = road_at(roads, "theta", state["s"])
    x = road_at(roads, "X", state["s"]) - state["e"] * torch.sin(th0)
    y = road_at(roads, "Y", state["s"]) + state["e"] * torch.cos(th0)
    return x, y, th0 + state["psi"]


def record_drives(n, seconds=40.0, generator=None, lane_label_share=0.3):
    """n drives by the expert, recorded as openpilot's training data would be: camera frames, noisy GNSS positions
    and noisy accelerometer readings (world frame), lane line labels for some drives only, and the true path (for
    checking). The expert wanders inside its lane like a person: its target offset drifts slowly.

    Returns a dict: frames (n, L, 1, H, W); speed (n, L) m/s, the car's own speedometer; gnss (n, L, 2) m; accel (n, L, 2) m/s^2; lane (n, L, 2, 6) m;
    lane_present (n, 2); has_lane (n,); true_pos (n, L, 2); true_vel (n, L, 2); roads; with L = seconds / DT."""
    g = generator
    roads = make_roads(n, g)
    state = start_state(roads, g)
    L = int(round(seconds / DT))
    d_lane = torch.tensor(LANE_D)
    frames, speed, gnss, accel, lane, tpos, tvel = [], [], [], [], [], [], []
    drift = 0.3 * torch.randn(n, generator=g)
    for _ in range(L):
        frames.append(render(roads, state, g))
        speed.append(state["v"].clone())
        lane.append(lane_geometry(roads, state, d_lane))
        x, y, th = world_pose(roads, state)
        a_lat, a_long = accel_of(state)
        tpos.append(torch.stack([x, y], 1))
        tvel.append(torch.stack([state["v"] * torch.cos(th), state["v"] * torch.sin(th)], 1))
        acc = torch.stack([a_long * torch.cos(th) - a_lat * torch.sin(th), a_long * torch.sin(th) + a_lat * torch.cos(th)], 1)
        gnss.append(tpos[-1] + GNSS_STD * torch.randn(n, 2, generator=g))
        accel.append(acc + ACCEL_STD * torch.randn(n, 2, generator=g))
        drift = drift - drift * DT / 3.0 + 0.35 * math.sqrt(2 * DT / 3.0) * torch.randn(n, generator=g)
        kappa_cmd, a_cmd = expert_command(roads, state, e_target=drift)
        kappa_cmd = kappa_cmd + 0.0005 * torch.randn(n, generator=g)
        state = world_step(roads, state, kappa_cmd, a_cmd)
        state, _ = reset_lane(roads, state)
    has_lane = (torch.rand(n, generator=g) < lane_label_share).float()
    return {"frames": torch.stack(frames, 1), "speed": torch.stack(speed, 1), "gnss": torch.stack(gnss, 1), "accel": torch.stack(accel, 1),
            "lane": torch.stack(lane, 1), "lane_present": roads["paint"].clone(), "has_lane": has_lane,
            "true_pos": torch.stack(tpos, 1), "true_vel": torch.stack(tvel, 1), "roads": roads}


N_TRAIN, N_HELD_OUT = 160, 32      # recorded drives of 40 s: training data, and held-out drives for open-loop scores
N_EVAL, N_RL = 32, 32              # unseen roads for the closed-loop scores, and roads for post-training
EVAL_STEPS = 150                   # one segment: 30 s of closed-loop driving after a 2 s warm-up
TEACHER = dict(dim=48, grid=(2, 2))     # the large model: 4 tokens per frame (Springbok: 32, a 4 x 8 grid)
STUDENT = dict(dim=32, grid=(1, 1))     # the small model: 1 pooled token per frame, as Scarab
MARGIN = 0.02                      # m: differences of reset-adjusted error under this are not read


def expert_drive(roads, steps, generator=None):
    """The simulator's expert on the same roads and with the same warm-up: the reference row of the table."""
    g = generator
    state = start_state(roads, g, offset_std=0.0)
    for _ in range(N_FRAMES - 1):
        kappa_cmd, a_cmd = expert_command(roads, state)
        state = world_step(roads, state, kappa_cmd, a_cmd)
    keys = ["offset", "reset", "acc_lat", "acc_long", "cmd_lat", "cmd_long", "speed", "fc_lat", "fc_long"]
    log = {k: [] for k in keys}
    for _ in range(steps):
        kappa_cmd, a_cmd = expert_command(roads, state)
        v = state["v"]
        state = world_step(roads, state, kappa_cmd, a_cmd)
        acc_lat, acc_long = accel_of(state)
        offset = state["e"]
        state, was_reset = reset_lane(roads, state)
        fc_lat, fc_long = expert_forecast(roads, state)
        for k, val in zip(keys, [offset, was_reset.float(), acc_lat, acc_long, kappa_cmd * v.clamp_min(3.0) ** 2, a_cmd, v,
                                 fc_lat, fc_long]):
            log[k].append(val)
    return {k: torch.stack(v, 1) for k, v in log.items()}


def closed_loop_row(log):
    """Segment scores plus the mean reward and the mean smoothness penalty of the commands."""
    row = segment_scores(log)
    r = reward_terms(log["acc_lat"], log["acc_long"], log["fc_lat"], log["fc_long"])
    prev_lat = torch.cat([log["cmd_lat"][:, :1], log["cmd_lat"][:, :-1]], 1)
    prev_long = torch.cat([log["cmd_long"][:, :1], log["cmd_long"][:, :-1]], 1)
    smooth = smoothness_cost(log["cmd_lat"], log["cmd_long"], prev_lat, prev_long, log["speed"])
    row["reward"] = float(r[:, 3:].mean())
    row["smooth"] = float(smooth[:, 1:].mean())
    return row


def plan_error(policy, data, n=512):
    """Open loop on held-out drives: mean distance (m) between the predicted and the labelled plan positions, over
    the 33 points of the last frame of n random windows."""
    n_idx, k_idx = sample_windows(data, n, policy.n_frames, torch.Generator().manual_seed(5))
    batch = window_batch(data, n_idx, k_idx, policy.n_frames)
    policy.eval()
    with torch.no_grad():
        out = policy(batch["frames"], torch.full((n, 2), 0.3), batch["speed"])
    return float((out["plan_mu"][:, -1, :, :2] - batch["plan"][:, -1, :, :2]).norm(dim=-1).mean())


def evaluate(policy, roads, held_out):
    row = closed_loop_row(drive(policy, roads, EVAL_STEPS, generator=torch.Generator().manual_seed(9)))
    row["plan"] = plan_error(policy, held_out)
    return row


def labelled(n, seed):
    d = record_drives(n, 40.0, torch.Generator().manual_seed(seed))
    pos, vel, acc = kalman_smooth(d["gnss"], d["accel"])
    d["plan"] = plan_labels(pos, vel, acc)
    d["smoothed_pos"] = pos
    return d


def verdict(a, b, margin=MARGIN):
    """Is a lower (better) than b by more than the margin?"""
    if a < b - margin:
        return "shown"
    if a > b + margin:
        return "NOT shown, the order is reversed"
    return "NOT shown, no clear difference"


def main():
    # One thread: these models are small, and the run time stays close from one machine to the next.
    torch.set_num_threads(1)
    t0 = time.time()

    # ---- 1. labels without humans ----
    data = labelled(N_TRAIN, 0)
    held_out = labelled(N_HELD_OUT, 77)
    raw = float((data["gnss"] - data["true_pos"]).norm(dim=-1).mean())
    fused = float((data["smoothed_pos"] - data["true_pos"]).norm(dim=-1).mean())
    n_windows = data["plan"].shape[0] * (data["plan"].shape[1] - N_FRAMES + 1)
    print(f"[1] Data: {N_TRAIN} recorded drives of 40 s at 5 frames a second ({int(data['has_lane'].sum())} with lane labels),"
          f" {N_HELD_OUT} held-out drives.")
    print(f"    Kalman filter and smoother on GNSS + accelerometer: position error {fused:.2f} m, raw GNSS {raw:.2f} m.")
    print(f"    Plan labels: 33 points over 10 s for every frame with 10 s of future; {n_windows:,} training windows of 2 s.")

    # ---- 2. pre-training the large model ----
    torch.manual_seed(0)
    teacher = DrivingPolicy(**TEACHER)
    teacher.set_plan_stats(data["plan"])
    t = time.time()
    losses = pretrain(teacher, data, 800, generator=torch.Generator().manual_seed(1))
    n_teacher = sum(p.numel() for p in teacher.parameters())
    print(f"\n[2] Large model: width {TEACHER['dim']}, {teacher.per_frame} tokens per frame, 4 causal layers of 8 heads,"
          f" {n_teacher:,} parameters.")
    print(f"    Pre-trained by imitation for 800 steps of 32 windows ({time.time() - t:.0f}s); loss"
          f" {sum(losses[:20]) / 20:.2f} -> {sum(losses[-20:]) / 20:.2f}.")

    eval_roads = make_roads(N_EVAL, torch.Generator().manual_seed(1234))
    rows = {"expert driver (reference)": closed_loop_row(expert_drive(eval_roads, EVAL_STEPS, torch.Generator().manual_seed(9)))}
    rows["expert driver (reference)"]["plan"] = float("nan")
    rows["large, imitation"] = evaluate(teacher, eval_roads, held_out)
    imitation = copy.deepcopy(teacher)

    # ---- 3. the small model: pre-training, then mid-training with the large model's predictions ----
    torch.manual_seed(1)
    student = DrivingPolicy(**STUDENT)
    student.set_plan_stats(data["plan"])
    t = time.time()
    pretrain(student, data, 400, generator=torch.Generator().manual_seed(2))
    distill(student, imitation, data, 400, gt_weight=1.0, generator=torch.Generator().manual_seed(3))
    n_student = sum(p.numel() for p in student.parameters())
    print(f"\n[3] Small model: width {STUDENT['dim']}, 1 pooled token per frame, {n_student:,} parameters."
          f" 400 steps of pre-training, then 400 of L_GT + L_KD ({time.time() - t:.0f}s).")
    rows["small, mid-trained"] = evaluate(student, eval_roads, held_out)

    # ---- 4. post-training the large model with TD3 ----
    rl_roads = make_roads(N_RL, torch.Generator().manual_seed(4321))
    t = time.time()
    res = post_train(teacher, rl_roads, 3, generator=torch.Generator().manual_seed(4))
    print(f"\n[4] Post-training: TD3 on the action head only, encoder and transformer frozen; 3 rounds of {N_RL} roads,"
          f" 1000 updates a round ({time.time() - t:.0f}s).")
    print("    Mean reward of the exploring rollouts, per round: " + ", ".join(f"{h:.3f}" for h in res["history"]))
    rows["large, post-trained"] = evaluate(teacher, eval_roads, held_out)

    # ---- 5. the final distillation pass on cached simulation windows ----
    t = time.time()
    cache_log = drive(teacher, rl_roads, EVAL_STEPS, generator=torch.Generator().manual_seed(5), record=True)
    cache = {"frames": cache_log["frames"], "speed": cache_log["speeds"], "lookahead": cache_log["lookahead"]}
    before = copy.deepcopy(student)
    distill(student, teacher, cache, 300, lr=0.0003, gt_weight=0.0, anchor_weight=1.0,
            generator=torch.Generator().manual_seed(6))
    dw = float(sum(((a - b) ** 2).sum() for a, b in zip(student.parameters(), before.parameters())))
    n_cached = N_RL * (cache["frames"].shape[1] - N_FRAMES + 1)
    print(f"\n[5] Final pass: L_KD + ||dW||^2 on {n_cached:,} cached windows driven by the post-trained large model,"
          f" 300 steps ({time.time() - t:.0f}s); ||dW||^2 = {dw:.3f}.")
    rows["small, final pass"] = evaluate(student, eval_roads, held_out)

    # ---- 6. the table ----
    print(f"\n[6] {N_EVAL} unseen roads, 30 s each, closed loop; plan error open loop on the held-out drives:")
    print(f"      {'':28s} {'plan err':>8s} {'lat MAE':>8s} {'resets':>7s} {'adjusted':>9s} {'reward':>7s} {'smooth':>7s}")
    for name, r in rows.items():
        plan = "     -  " if r["plan"] != r["plan"] else f"{r['plan']:8.2f}"
        print(f"      {name:28s} {plan} {r['mae']:8.3f} {r['resets']:7.3f} {r['adjusted']:9.3f} {r['reward']:7.3f} {r['smooth']:7.3f}")
    print("      (m, m, resets per segment, m: MAE + 3/26 m per reset, reward per step out of 3, penalty per step)")

    # ---- 7. what carried over ----
    imi, post = rows["large, imitation"], rows["large, post-trained"]
    mid, fin = rows["small, mid-trained"], rows["small, final pass"]
    print(f"\n[7] What this small run does and does not show (one seed, {N_EVAL} roads; differences under {MARGIN} m are not read):")
    print(f"    - Post-training lowers the reset-adjusted error of the large model: {post['adjusted']:.3f} against"
          f" {imi['adjusted']:.3f}: {verdict(post['adjusted'], imi['adjusted'])}.")
    print(f"      Its mean reward went from {imi['reward']:.3f} to {post['reward']:.3f} per step: the reward is what TD3"
          " maximizes, and the change is small.")
    print(f"    - The final pass brings the small model closer to the post-trained large one: {fin['adjusted']:.3f} against"
          f" {mid['adjusted']:.3f} before it: {verdict(fin['adjusted'], mid['adjusted'])}.")
    print(f"    - The small model trails the large one: {fin['adjusted']:.3f} against {post['adjusted']:.3f}"
          f" ({'it trails' if fin['adjusted'] > post['adjusted'] + MARGIN else 'no clear gap'}).")
    print("      (Reported results, all segments: Springbok MAE 0.275 m with 0.283 resets per segment, Scarab 0.279 m with 0.309,")
    print("      openpilot 0.11.2 0.288 m with 0.310. Those come from real driving data in far richer simulators.)")
    print("    The expert row is the simulator's own driver, the source of both the training data and the reward's forecast;")
    print("    it scores a perfect 3 because the forecast it is compared with is its own. One seed is an observation, not a law:")
    print("    another CPU or thread count changes the order of floating-point sums and with it the training path, so your")
    print("    numbers will differ from the ones in the project description.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()


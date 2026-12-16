# openpilot 1.0 from Scratch in PyTorch: A Small Driving Policy, End to End

openpilot 1.0 is comma.ai's end-to-end driving model. A vision encoder turns each camera frame into a few tokens, a causal temporal transformer reads a short history of them and predicts a plan of the car's motion over the next 10 seconds, and plain formulas turn that plan into a steering curvature and an acceleration. Its model card covers how the labels come from the cars' own sensors, how a large model is pre-trained by imitation and tested in closed loop, how it is post-trained with reinforcement learning against a reward, and how a small model learns from the large one by distillation. This project builds that pipeline from scratch in PyTorch at CPU size. The plan grid, the losses, the reward, the smoothness penalty, the reset-adjusted error and the distillation objective follow the card. What it leaves open (the network insides, the data, the sizes, the simulator and the RL algorithm's settings) is this project's own small version.

You build a Kalman filter and smoother that turn noisy GNSS and accelerometer readings into motion labels; plan labels of 33 points on the grid t_i = 10 (i/32)^2 seconds; the formulas from plan to steering and acceleration; a frame encoder that pools its patch tokens to a small grid; a transformer block whose mask lets a frame see its own tokens and the past but never the future; the driving policy with Laplace heads; the Laplace negative log likelihood and the weighted pre-training loss; the imitation training loop; a closed-loop drive with resets and the reset-adjusted error (lateral MAE plus 3/26 m per reset); the reward max(0, 3 - e_lat - e_long) and the smoothness penalty 0.15 j_lat^2 + 0.05 j_long^2 + 20 times the squared curvature rate; a TD3 update with twin critics; post-training on the action head; and distillation with L_KD plus a penalty on the weight change.

The world is a small simulator given in the starter code: a car on winding roads seen from above as a 16 x 32 picture of lane lines, with lags on steering and throttle, and a simulated human driver who drifts inside the lane. The large model has width 48 and 4 tokens a frame (137,722 parameters); the small one has width 32 and 1 token a frame (73,802 parameters).

Where this differs from openpilot: one top-down picture stands in for two cameras; there is no learned world model, so the reward's reference plan comes from the simulator's own driver run 0.6 s ahead; the car's speed is an input, because it could not be learned from these small pictures at this budget; there are no lead car, traffic light or desire inputs; the reconstruction loss is a pixel loss without LPIPS; the large model has 4 tokens a frame where Springbok has 32; the small model is not post-trained with RL itself, only distilled from the post-trained large one; and rollouts run one after another, not in parallel. TD3 needed the smoothness term to stay stable: without it the policy diverged into many resets.

In one run of the final script on the site's CPU image (2.5 minutes, one seed), on 32 unseen roads of 30 s each, the reset-adjusted error of the large model was 0.336 m after imitation and 0.247 m after TD3 post-training (lateral MAE 0.250 to 0.168 m, resets per segment 0.750 to 0.688). Its mean reward did not rise with it: 2.414 before and 2.391 after, out of 3. The small model reached 0.407 m after pre-training and mid-training with L_GT + L_KD, and 0.301 m after the final distillation pass from the post-trained large model, so it still trails the large one. The open-loop plan error on held-out drives was 3.94 for the large model and 4.54 for the small one. The simulator's driver scores 0.015 m and a perfect 3, since the reference plan is its own.

Two more runs of the same script (one on the site's image, one on a laptop CPU) tell the same story with different digits: post-training lowered the large model's adjusted error from 0.328 to 0.252 m and from 0.335 to 0.249 m, the final pass took the small model from 0.469 to 0.313 m and from 0.453 to 0.324 m, and in all three runs the mean reward fell slightly (by 0.015 to 0.023) while the error fell. The reward is what TD3 maximizes, so at this scale the gain shows up in lane keeping, not in the reward itself. The card's reported results come from real driving in far richer simulators and are not comparable in size: reset-adjusted lateral MAE of 0.275 m with 0.283 resets per segment for Springbok, 0.279 m with 0.309 for Scarab and 0.288 m with 0.310 for openpilot 0.11.2. On another CPU your numbers will differ.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** kalman_smooth
- [x] **2.** plan_labels
- [x] **3.** plan_to_action
- [x] **4.** FrameEncoder
- [x] **5.** TemporalBlock
- [x] **6.** DrivingPolicy
- [x] **7.** laplace_nll
- [x] **8.** pretrain_loss
- [x] **9.** pretrain
- [x] **10.** drive
- [x] **11.** reward_terms
- [x] **12.** td3_update
- [x] **13.** post_train
- [x] **14.** distill

## Results

```
[1] Data: 160 recorded drives of 40 s at 5 frames a second (49 with lane labels), 32 held-out drives.
    Kalman filter and smoother on GNSS + accelerometer: position error 0.19 m, raw GNSS 1.00 m.
    Plan labels: 33 points over 10 s for every frame with 10 s of future; 22,560 training windows of 2 s.

[2] Large model: width 48, 4 tokens per frame, 4 causal layers of 8 heads, 137,722 parameters.
    Pre-trained by imitation for 800 steps of 32 windows (48s); loss 7.09 -> -1.62.

[3] Small model: width 32, 1 pooled token per frame, 73,802 parameters. 400 steps of pre-training, then 400 of L_GT + L_KD (29s).

[4] Post-training: TD3 on the action head only, encoder and transformer frozen; 3 rounds of 32 roads, 1000 updates a round (18s).
    Mean reward of the exploring rollouts, per round: 2.370, 2.324, 2.375

[5] Final pass: L_KD + ||dW||^2 on 4,832 cached windows driven by the post-trained large model, 300 steps (18s); ||dW||^2 = 0.227.

[6] 32 unseen roads, 30 s each, closed loop; plan error open loop on the held-out drives:
                                   plan err  lat MAE  resets  adjusted  reward  smooth
      expert driver (reference)         -      0.015   0.000     0.015   3.000   0.022
      large, imitation                 3.96    0.253   0.719     0.336   2.409   0.025
      small, mid-trained               4.58    0.257   1.594     0.441   2.330   0.059
      large, post-trained              3.96    0.162   0.719     0.245   2.400   0.022
      small, final pass                4.57    0.202   1.094     0.328   2.344   0.054
      (m, m, resets per segment, m: MAE + 3/26 m per reset, reward per step out of 3, penalty per step)

[7] What this small run does and does not show (one seed, 32 roads; differences under 0.02 m are not read):
    - Post-training lowers the reset-adjusted error of the large model: 0.245 against 0.336: shown.
      Its mean reward went from 2.409 to 2.400 per step: the reward is what TD3 maximizes, and the change is small.
    - The final pass brings the small model closer to the post-trained large one: 0.328 against 0.441 before it: shown.
    - The small model trails the large one: 0.328 against 0.245 (it trails).
      (Reported results, all segments: Springbok MAE 0.275 m with 0.283 resets per segment, Scarab 0.279 m with 0.309,
      openpilot 0.11.2 0.288 m with 0.310. Those come from real driving data in far richer simulators.)
    The expert row is the simulator's own driver, the source of both the training data and the reward's forecast;
    it scores a perfect 3 because the forecast it is compared with is its own. One seed is an observation, not a law:
    another CPU or thread count changes the order of floating-point sums and with it the training path, so your
    numbers will differ from the ones in the project description.

[done in 128s]
```

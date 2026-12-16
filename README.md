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

---

Built on Deep-ML.

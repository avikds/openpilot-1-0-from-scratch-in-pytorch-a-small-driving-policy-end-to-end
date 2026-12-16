# Results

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

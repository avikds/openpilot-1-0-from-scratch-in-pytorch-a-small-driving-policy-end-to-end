"""
openpilot 1.0 from Scratch in PyTorch: A Small Driving Policy, End to End

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - kalman_smooth
import torch

def kalman_smooth(gnss, accel, dt=0.2, gnss_std=0.8, accel_std=0.1, jerk_std=1.0):
    """
    Recover a vehicle's motion using a Kalman filter and an RTS smoother.

    Each spatial axis is processed independently using the state:

        x = [position, velocity, acceleration]

    The constant-acceleration model assumes white jerk as process noise.
    GNSS positions and accelerometer measurements are fused at every
    frame except frame 0, whose state is initialized directly.

    Args:
        gnss (torch.Tensor): GNSS positions in the world frame,
            with shape (B, L, 2), measured in meters.
        accel (torch.Tensor): Accelerometer readings in the world frame,
            with shape (B, L, 2), measured in m/s^2.
        dt (float): Time interval between consecutive frames, in seconds.
        gnss_std (float): Standard deviation of GNSS position noise.
        accel_std (float): Standard deviation of accelerometer noise.
        jerk_std (float): Standard deviation of white jerk process noise.

    Returns:
        tuple:
            pos: Smoothed positions, shape (B, L, 2), float32.
            vel: Smoothed velocities, shape (B, L, 2), float32.
            acc: Smoothed accelerations, shape (B, L, 2), float32.
    """
    # Validate input dimensions and parameters.
    if gnss.ndim != 3 or accel.ndim != 3:
        raise ValueError("gnss and accel must have shape (B, L, 2).")

    if gnss.shape != accel.shape or gnss.shape[-1] != 2:
        raise ValueError("gnss and accel must have the same shape (B, L, 2).")

    if gnss.shape[1] == 0:
        raise ValueError("Each drive must contain at least one frame.")

    if dt <= 0:
        raise ValueError("dt must be positive.")

    if gnss_std <= 0 or accel_std <= 0 or jerk_std <= 0:
        raise ValueError("All noise standard deviations must be positive.")

    # Perform all filtering and smoothing calculations in float64.
    device = gnss.device
    gnss = gnss.to(device=device, dtype=torch.float64)
    accel = accel.to(device=device, dtype=torch.float64)

    batch_size, seq_len, _ = gnss.shape

    delta = float(dt)
    delta2 = delta ** 2

    # ---------------------------------------------------------
    # 1. State transition model and process noise covariance
    # ---------------------------------------------------------

    # State: [position, velocity, acceleration].
    F = torch.tensor(
        [
            [1.0, delta, delta2 / 2.0],
            [0.0, 1.0, delta],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
        device=device,
    )

    # White jerk process noise covariance.
    Q_base = torch.tensor(
        [
            [delta**5 / 20.0, delta**4 / 8.0, delta**3 / 6.0],
            [delta**4 / 8.0, delta**3 / 3.0, delta**2 / 2.0],
            [delta**3 / 6.0, delta**2 / 2.0, delta],
        ],
        dtype=torch.float64,
        device=device,
    )

    q = jerk_std ** 2
    Q = q * Q_base

    # ---------------------------------------------------------
    # 2. Measurement model and measurement noise covariance
    # ---------------------------------------------------------

    # Measurements contain position and acceleration.
    H = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
        device=device,
    )

    R = torch.diag(
        torch.tensor(
            [gnss_std**2, accel_std**2],
            dtype=torch.float64,
            device=device,
        )
    )

    I3 = torch.eye(3, dtype=torch.float64, device=device)

    # ---------------------------------------------------------
    # 3. Initialize the state and covariance
    # ---------------------------------------------------------

    # Initial state:
    # [first GNSS position, zero velocity, first acceleration].
    x0 = torch.stack(
        (
            gnss[:, 0, :],
            torch.zeros_like(gnss[:, 0, :]),
            accel[:, 0, :],
        ),
        dim=-1,
    )

    # Initial covariance:
    # P0 = diag(gnss_std^2, 30^2, accel_std^2).
    P0 = torch.diag(
        torch.tensor(
            [
                gnss_std**2,
                30.0**2,
                accel_std**2,
            ],
            dtype=torch.float64,
            device=device,
        )
    )

    # Expand the initial covariance across all drives and axes.
    P0 = P0.expand(batch_size, 2, 3, 3).clone()

    # Store filtered states and covariances.
    filtered_states = [x0]
    filtered_covariances = [P0]

    # Store predicted states and covariances for the RTS pass.
    predicted_states = [None] * seq_len
    predicted_covariances = [None] * seq_len

    # ---------------------------------------------------------
    # 4. Forward Kalman filtering
    # ---------------------------------------------------------

    # Frame 0 receives no measurement update.
    # Filtering begins at frame 1.
    for t in range(1, seq_len):

        x_prev = filtered_states[-1]
        P_prev = filtered_covariances[-1]

        # Predict the state:
        # x_pred = F @ x_prev
        x_pred = torch.matmul(
            F,
            x_prev.unsqueeze(-1),
        ).squeeze(-1)

        # Predict the covariance:
        # P_pred = F @ P_prev @ F.T + Q
        P_pred = F @ P_prev @ F.T + Q

        # Maintain numerical symmetry of the covariance matrix.
        P_pred = 0.5 * (
            P_pred + P_pred.transpose(-1, -2)
        )

        predicted_states[t] = x_pred
        predicted_covariances[t] = P_pred

        # Construct the measurement vector:
        # z_t = [GNSS position, accelerometer reading].
        # Shape: (B, 2, 2).
        z_t = torch.stack(
            (
                gnss[:, t, :],
                accel[:, t, :],
            ),
            dim=-1,
        )

        # Innovation:
        # y = z_t - H @ x_pred
        innovation = z_t.unsqueeze(-1) - torch.matmul(
            H,
            x_pred.unsqueeze(-1),
        )

        # Innovation covariance:
        # S = H @ P_pred @ H.T + R
        PHt = P_pred @ H.T
        S = H @ PHt + R

        # Kalman gain:
        # K = P_pred @ H.T @ inverse(S)
        #
        # torch.linalg.solve is used instead of explicitly
        # computing the matrix inverse for numerical stability.
        K = torch.linalg.solve(
            S,
            PHt.transpose(-1, -2),
        ).transpose(-1, -2)

        # Update the estimated state:
        # x_filt = x_pred + K @ innovation
        x_filt = x_pred + (
            K @ innovation
        ).squeeze(-1)

        # Update the covariance:
        # P_filt = (I - K @ H) @ P_pred
        P_filt = (I3 - K @ H) @ P_pred

        # Reduce numerical asymmetry from floating-point operations.
        P_filt = 0.5 * (
            P_filt + P_filt.transpose(-1, -2)
        )

        filtered_states.append(x_filt)
        filtered_covariances.append(P_filt)

    # ---------------------------------------------------------
    # 5. Rauch-Tung-Striebel backward smoothing
    # ---------------------------------------------------------

    # Begin with the forward-filtered state estimates.
    smoothed_states = filtered_states.copy()

    # Move backward from the second-last frame to frame 0.
    for t in range(seq_len - 2, -1, -1):

        P_filt = filtered_covariances[t]
        P_pred_next = predicted_covariances[t + 1]

        # RTS smoothing gain:
        # C_t = P_t @ F.T @ inverse(P_pred[t + 1])
        cross_covariance = P_filt @ F.T

        C = torch.linalg.solve(
            P_pred_next,
            cross_covariance.transpose(-1, -2),
        ).transpose(-1, -2)

        # Smoothed state correction:
        # x_smooth[t] = x_filt[t] +
        #     C_t @ (x_smooth[t+1] - x_pred[t+1])
        correction = (
            C
            @ (
                smoothed_states[t + 1]
                - predicted_states[t + 1]
            ).unsqueeze(-1)
        ).squeeze(-1)

        smoothed_states[t] = filtered_states[t] + correction

    # ---------------------------------------------------------
    # 6. Extract position, velocity, and acceleration
    # ---------------------------------------------------------

    # Shape: (B, L, 2, 3).
    smoothed = torch.stack(smoothed_states, dim=1)

    # Extract the three state components.
    pos = smoothed[..., 0].to(dtype=torch.float32)
    vel = smoothed[..., 1].to(dtype=torch.float32)
    acc = smoothed[..., 2].to(dtype=torch.float32)

    return pos, vel, acc


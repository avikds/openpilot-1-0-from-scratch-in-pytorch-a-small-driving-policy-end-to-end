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

# Step 2 - plan_labels
def plan_times(n=33, horizon=10.0):
    """
    Generate a quadratic time grid with finer spacing near the present.

    Args:
        n: Number of time points.
        horizon: Total prediction horizon in seconds.

    Returns:
        A float32 tensor of shape (n,).
    """
    if not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer greater than or equal to 2.")

    if horizon <= 0:
        raise ValueError("horizon must be positive.")

    # Quadratic spacing gives higher temporal resolution near t = 0.
    i = torch.arange(n, dtype=torch.float32)
    return horizon * (i / (n - 1)).square()


def plan_labels(pos, vel, acc, dt=0.2, horizon=10.0, n=33):
    """
    Construct future driving-plan labels in the vehicle's local frame.

    Each plan contains six quantities:
        1. x position (m), relative to the current vehicle position.
        2. y position (m), relative to the current vehicle position.
        3. Heading change (rad), relative to the current heading.
        4. Speed (m/s).
        5. Yaw rate (rad/s).
        6. Longitudinal acceleration (m/s^2).

    Future states are linearly interpolated onto the quadratic time grid.

    Args:
        pos: World-frame positions, shape (B, L, 2).
        vel: World-frame velocities, shape (B, L, 2).
        acc: World-frame accelerations, shape (B, L, 2).
        dt: Time interval between consecutive frames.
        horizon: Prediction horizon in seconds.
        n: Number of future plan points.

    Returns:
        Tensor of shape (B, L - horizon/dt, n, 6).

    Raises:
        ValueError: If inputs have invalid shapes or the drive is
                    too short to cover the prediction horizon.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if pos.ndim != 3 or vel.ndim != 3 or acc.ndim != 3:
        raise ValueError("pos, vel, and acc must have shape (B, L, 2).")

    if pos.shape != vel.shape or pos.shape != acc.shape:
        raise ValueError("pos, vel, and acc must have matching shapes.")

    if pos.shape[-1] != 2:
        raise ValueError("The last dimension must contain two spatial axes.")

    if not pos.is_floating_point():
        raise ValueError("Input tensors must have floating-point dtype.")

    if dt <= 0 or horizon <= 0:
        raise ValueError("dt and horizon must be positive.")

    # The horizon must correspond to an integer number of frames.
    frame_count_float = horizon / dt
    frame_count = round(frame_count_float)

    if abs(frame_count_float - frame_count) > 1e-6:
        raise ValueError("horizon must be an integer multiple of dt.")

    if n < 2:
        raise ValueError("n must be at least 2.")

    B, L, _ = pos.shape

    # We need one starting frame and enough subsequent frames
    # to cover the complete prediction horizon.
    num_anchors = L - frame_count

    if num_anchors <= 0:
        raise ValueError(
            f"Drive is too short. At least {frame_count + 1} "
            "frames are required."
        )

    # ---------------------------------------------------------
    # 2. Generate the quadratic prediction time grid.
    # ---------------------------------------------------------

    times = plan_times(n, horizon).to(
        device=pos.device,
        dtype=pos.dtype,
    )

    # Convert prediction times into fractional frame indices.
    frame_offsets = times / dt

    # Identify the two neighboring frames for interpolation.
    lower_offsets = torch.floor(frame_offsets).long()
    lower_offsets = lower_offsets.clamp(max=frame_count)

    upper_offsets = (lower_offsets + 1).clamp(max=frame_count)

    # Interpolation weights.
    alpha = (
        frame_offsets - lower_offsets.to(frame_offsets.dtype)
    ).view(1, 1, n, 1)

    # ---------------------------------------------------------
    # 3. Interpolate future positions, velocities, and
    #    accelerations.
    # ---------------------------------------------------------

    # Valid starting frames for complete 10-second plans.
    anchors = torch.arange(
        num_anchors,
        device=pos.device,
    )

    # Absolute frame indices for both interpolation endpoints.
    lower_indices = anchors[:, None] + lower_offsets[None, :]
    upper_indices = anchors[:, None] + upper_offsets[None, :]

    # Interpolate positions.
    p0 = pos[:, lower_indices, :]
    p1 = pos[:, upper_indices, :]

    future_pos = p0 + alpha * (p1 - p0)

    # Interpolate velocities.
    v0 = vel[:, lower_indices, :]
    v1 = vel[:, upper_indices, :]

    future_vel = v0 + alpha * (v1 - v0)

    # Interpolate accelerations.
    a0 = acc[:, lower_indices, :]
    a1 = acc[:, upper_indices, :]

    future_acc = a0 + alpha * (a1 - a0)

    # ---------------------------------------------------------
    # 4. Transform positions into the vehicle's local frame.
    # ---------------------------------------------------------

    # Current position and velocity at each anchor frame.
    current_pos = pos[:, :num_anchors, :]
    current_vel = vel[:, :num_anchors, :]

    # Current vehicle heading in the world frame.
    theta0 = torch.atan2(
        current_vel[..., 1],
        current_vel[..., 0],
    )

    cos_theta = torch.cos(theta0).unsqueeze(-1)
    sin_theta = torch.sin(theta0).unsqueeze(-1)

    # Position relative to the current vehicle location.
    displacement = future_pos - current_pos.unsqueeze(2)

    dx = displacement[..., 0]
    dy = displacement[..., 1]

    # Rotate world-frame displacement into the car's frame.
    # Positive y points to the left of the vehicle.
    local_x = cos_theta * dx + sin_theta * dy
    local_y = -sin_theta * dx + cos_theta * dy

    # ---------------------------------------------------------
    # 5. Calculate relative heading change.
    # ---------------------------------------------------------

    # Heading at each interpolated future time.
    future_heading = torch.atan2(
        future_vel[..., 1],
        future_vel[..., 0],
    )

    # Compute consecutive heading differences.
    heading_diff = (
        future_heading[..., 1:] - future_heading[..., :-1]
    )

    # Wrap angular differences into [-pi, pi].
    heading_diff = torch.atan2(
        torch.sin(heading_diff),
        torch.cos(heading_diff),
    )

    # Unwrap heading changes to maintain continuity.
    heading_change = torch.cat(
        [
            torch.zeros_like(future_heading[..., :1]),
            torch.cumsum(heading_diff, dim=-1),
        ],
        dim=-1,
    )

    # ---------------------------------------------------------
    # 6. Calculate speed, yaw rate, and longitudinal acceleration.
    # ---------------------------------------------------------

    vx = future_vel[..., 0]
    vy = future_vel[..., 1]

    ax = future_acc[..., 0]
    ay = future_acc[..., 1]

    # Vehicle speed.
    speed = torch.linalg.vector_norm(
        future_vel,
        dim=-1,
    )

    speed_squared = vx.square() + vy.square()

    eps = 1e-8

    # Yaw rate:
    # omega = (vx * ay - vy * ax) / (vx^2 + vy^2)
    #
    # This is the signed angular velocity of the vehicle.
    yaw_rate_numerator = vx * ay - vy * ax

    yaw_rate = torch.where(
        speed_squared > eps,
        yaw_rate_numerator / speed_squared.clamp_min(eps),
        torch.zeros_like(speed_squared),
    )

    # Longitudinal acceleration:
    # a_long = (vx * ax + vy * ay) / speed
    longitudinal_acc = vx * ax + vy * ay

    longitudinal_acc = torch.where(
        speed > eps,
        longitudinal_acc / speed.clamp_min(eps),
        torch.zeros_like(speed),
    )

    # ---------------------------------------------------------
    # 7. Assemble the final six-dimensional plan labels.
    # ---------------------------------------------------------

    plan = torch.stack(
        [
            local_x,
            local_y,
            heading_change,
            speed,
            yaw_rate,
            longitudinal_acc,
        ],
        dim=-1,
    )

    return plan

# Step 3 - plan_to_action
def plan_at(plan, column, t):
    """
    Read a plan column at arbitrary times using linear interpolation.

    The plan is defined on the quadratic time grid returned by
    plan_times(n). Query times are clamped to the grid boundaries.

    Args:
        plan: Float tensor of shape (B, n, 6).
        column: Column index to retrieve:
            0 = x position
            1 = y position
            2 = heading
            3 = speed
            4 = yaw rate
            5 = forward acceleration
        t: Query times in seconds, shape (B,).

    Returns:
        Tensor of shape (B,) containing interpolated values.
    """

    # Validate inputs.
    if plan.ndim != 3 or plan.shape[-1] != 6:
        raise ValueError("plan must have shape (B, n, 6).")

    if plan.shape[1] < 2:
        raise ValueError("plan must contain at least two time points.")

    if not isinstance(column, int) or not 0 <= column < 6:
        raise ValueError("column must be an integer between 0 and 5.")

    B, n, _ = plan.shape

    if t.ndim != 1 or t.shape[0] != B:
        raise ValueError("t must have shape (B,).")

    if not plan.is_floating_point():
        raise ValueError("plan must have a floating-point dtype.")

    # Obtain the time grid used by the plan.
    grid = plan_times(n).to(
        device=plan.device,
        dtype=plan.dtype,
    )

    # Move query times to the plan's device and dtype.
    # Clamp queries to the valid time interval.
    query = t.to(
        device=plan.device,
        dtype=plan.dtype,
    ).clamp(min=grid[0], max=grid[-1])

    # Find the upper interpolation index.
    # right=True ensures an exact grid-time match uses that point
    # as the lower endpoint with interpolation weight zero.
    upper_idx = torch.searchsorted(
        grid,
        query.contiguous(),
        right=True,
    )

    # Keep both interpolation indices within valid boundaries.
    upper_idx = upper_idx.clamp(min=1, max=n - 1)
    lower_idx = upper_idx - 1

    # Retrieve the two surrounding grid times.
    t0 = grid[lower_idx]
    t1 = grid[upper_idx]

    # Calculate linear interpolation weights.
    alpha = (query - t0) / (t1 - t0)

    # Select the requested plan column.
    values = plan[:, :, column]

    # Gather the values at the lower and upper indices.
    y0 = values.gather(
        dim=1,
        index=lower_idx.unsqueeze(1),
    ).squeeze(1)

    y1 = values.gather(
        dim=1,
        index=upper_idx.unsqueeze(1),
    ).squeeze(1)

    # Linear interpolation:
    # y(t) = y0 + alpha * (y1 - y0)
    return y0 + alpha * (y1 - y0)


def plan_to_action(plan, t_s, t_a):
    """
    Convert a future driving plan into lateral and longitudinal
    acceleration targets.

    Steering-related acceleration:
        a_lat = v0 * (2 * dpsi / t_s - w0)

    Longitudinal acceleration:
        a_long = 2 * dv / t_a - a0

    Args:
        plan: Float tensor of shape (B, n, 6).
        t_s: Steering lookahead times, shape (B,).
        t_a: Acceleration lookahead times, shape (B,).

    Returns:
        Tensor of shape (B, 2), containing:
            Column 0: Lateral acceleration (m/s^2).
            Column 1: Longitudinal acceleration (m/s^2).
    """

    # Validate the plan.
    if plan.ndim != 3 or plan.shape[-1] != 6:
        raise ValueError("plan must have shape (B, n, 6).")

    B = plan.shape[0]

    # Validate lookahead time dimensions.
    if t_s.ndim != 1 or t_s.shape[0] != B:
        raise ValueError("t_s must have shape (B,).")

    if t_a.ndim != 1 or t_a.shape[0] != B:
        raise ValueError("t_a must have shape (B,).")

    if not plan.is_floating_point():
        raise ValueError("plan must have a floating-point dtype.")

    # Match the plan's device and dtype.
    t_s = t_s.to(device=plan.device, dtype=plan.dtype)
    t_a = t_a.to(device=plan.device, dtype=plan.dtype)

    # Lookahead times must be positive because they appear
    # in the denominators of the action equations.
    if torch.any(t_s <= 0) or torch.any(t_a <= 0):
        raise ValueError("Lookahead times must be positive.")

    # ---------------------------------------------------------
    # 1. Extract the initial vehicle state.
    # ---------------------------------------------------------

    # Plan columns:
    # 2 = heading
    # 3 = speed
    # 4 = yaw rate
    # 5 = forward acceleration

    v0 = plan[:, 0, 3]
    w0 = plan[:, 0, 4]
    a0 = plan[:, 0, 5]

    psi0 = plan[:, 0, 2]

    # ---------------------------------------------------------
    # 2. Calculate the heading change at the steering horizon.
    # ---------------------------------------------------------

    psi_s = plan_at(plan, 2, t_s)

    # Heading change relative to the initial plan point.
    dpsi = psi_s - psi0

    # ---------------------------------------------------------
    # 3. Calculate the speed change at the acceleration horizon.
    # ---------------------------------------------------------

    v_a = plan_at(plan, 3, t_a)

    # Speed change relative to the initial speed.
    dv = v_a - v0

    # ---------------------------------------------------------
    # 4. Convert the plan into acceleration targets.
    # ---------------------------------------------------------

    # Lateral acceleration:
    # a_lat = v0 * (2 * dpsi / t_s - w0)
    a_lat = v0 * (
        2.0 * dpsi / t_s - w0
    )

    # Longitudinal acceleration:
    # a_long = 2 * dv / t_a - a0
    a_long = (
        2.0 * dv / t_a - a0
    )

    # Return [lateral acceleration, longitudinal acceleration].
    return torch.stack(
        [a_lat, a_long],
        dim=-1,
    )

# Step 4 - FrameEncoder
import torch.nn as nn


class FrameEncoder(nn.Module):
    """
    Convert camera frames into spatially pooled visual tokens.

    Each frame is divided into non-overlapping patches. Every patch
    is embedded into a feature vector, receives a learnable positional
    embedding, and passes through a residual MLP.

    The resulting patch tokens are spatially averaged into the
    requested output grid.

    Input:
        frames: Tensor of shape (N, 1, H, W).

    Output:
        Tensor of shape (N, grid[0] * grid[1], dim).
    """

    def __init__(self, dim=32, grid=(1, 1), patch=4, image=(16, 32)):
        super().__init__()

        # Convert spatial configurations into tuples.
        grid = tuple(grid)
        image = tuple(image)

        # Validate constructor arguments.
        if len(grid) != 2 or len(image) != 2:
            raise ValueError("grid and image must each contain two dimensions.")

        if patch <= 0:
            raise ValueError("patch must be positive.")

        if dim <= 0:
            raise ValueError("dim must be positive.")

        if any(side <= 0 for side in image):
            raise ValueError("Image dimensions must be positive.")

        if any(side <= 0 for side in grid):
            raise ValueError("Grid dimensions must be positive.")

        # Every image dimension must be divisible by the patch size.
        if image[0] % patch != 0 or image[1] % patch != 0:
            raise ValueError(
                "Each image dimension must be divisible by patch."
            )

        # Number of patches along height and width.
        patch_rows = image[0] // patch
        patch_cols = image[1] // patch

        # The patch grid must be divisible by the requested output grid.
        if patch_rows % grid[0] != 0 or patch_cols % grid[1] != 0:
            raise ValueError(
                "Each patch-grid dimension must be divisible "
                "by its corresponding output-grid dimension."
            )

        # Store configuration.
        self.dim = dim
        self.grid = grid
        self.patches = (patch_rows, patch_cols)
        self.image = image

        # Total number of patches in one frame.
        n_patches = self.patches[0] * self.patches[1]

        # 1. Patch embedding.
        # Each non-overlapping image patch becomes a dim-dimensional token.
        self.embed = nn.Conv2d(
            1,
            dim,
            kernel_size=patch,
            stride=patch,
        )

        # 2. Learnable positional embeddings.
        self.pos = nn.Parameter(
            0.02 * torch.randn(n_patches, dim)
        )

        # 3. Residual MLP.
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

        # 4. Final layer normalization.
        self.norm = nn.LayerNorm(dim)

    def forward(self, frames):
        """
        Encode a batch of camera frames into spatial visual tokens.

        Args:
            frames: Tensor of shape (N, 1, H, W).

        Returns:
            Tensor of shape (N, grid[0] * grid[1], dim).
        """

        # Validate input dimensions.
        if frames.ndim != 4:
            raise ValueError("frames must have shape (N, 1, H, W).")

        if frames.shape[1] != 1:
            raise ValueError("frames must have exactly one input channel.")

        if tuple(frames.shape[-2:]) != self.image:
            raise ValueError(
                f"Expected image dimensions {self.image}, "
                f"but received {tuple(frames.shape[-2:])}."
            )

        N = frames.shape[0]

        # -----------------------------------------------------
        # 1. Generate patch tokens.
        # -----------------------------------------------------

        # Conv2d output:
        # (N, dim, patch_rows, patch_cols)
        x = self.embed(frames)

        # Flatten the spatial dimensions and transpose:
        # (N, dim, n_patches) -> (N, n_patches, dim)
        #
        # Flattening preserves row-by-row patch ordering.
        x = x.flatten(2).transpose(1, 2)

        # Add learnable positional embeddings.
        x = x + self.pos.unsqueeze(0)

        # -----------------------------------------------------
        # 2. Residual MLP and layer normalization.
        # -----------------------------------------------------

        # Apply the residual MLP and normalize the result.
        x = self.norm(x + self.mlp(x))

        # -----------------------------------------------------
        # 3. Spatial block averaging.
        # -----------------------------------------------------

        patch_rows, patch_cols = self.patches
        grid_rows, grid_cols = self.grid

        # Number of patch rows and columns in each output block.
        block_h = patch_rows // grid_rows
        block_w = patch_cols // grid_cols

        # Restore the two-dimensional patch-grid structure.
        x = x.reshape(
            N,
            patch_rows,
            patch_cols,
            self.dim,
        )

        # Divide the patch grid into spatial blocks.
        #
        # Shape:
        # (N, grid_rows, block_h, grid_cols, block_w, dim)
        x = x.reshape(
            N,
            grid_rows,
            block_h,
            grid_cols,
            block_w,
            self.dim,
        )

        # Average over the patch rows and columns inside each block.
        #
        # Result:
        # (N, grid_rows, grid_cols, dim)
        x = x.mean(dim=(2, 4))

        # -----------------------------------------------------
        # 4. Flatten the output grid into tokens.
        # -----------------------------------------------------

        # Preserve row-by-row output block ordering.
        # Final shape: (N, grid_rows * grid_cols, dim)
        x = x.reshape(
            N,
            grid_rows * grid_cols,
            self.dim,
        )

        return x

# Step 5 - TemporalBlock
import torch.nn.functional as F


def frame_causal_mask(n_frames, per_frame):
    """
    Construct a frame-level causal attention mask.

    Tokens are ordered frame by frame. Each frame contains
    `per_frame` consecutive tokens.

    A token belonging to frame i can attend to tokens belonging
    to frame j if and only if j <= i.

    Args:
        n_frames: Number of frames.
        per_frame: Number of tokens per frame.

    Returns:
        Boolean tensor of shape (N, N), where
        N = n_frames * per_frame.

        True indicates that attention is allowed.
        False indicates that attention is blocked.
    """

    if not isinstance(n_frames, int) or n_frames <= 0:
        raise ValueError("n_frames must be a positive integer.")

    if not isinstance(per_frame, int) or per_frame <= 0:
        raise ValueError("per_frame must be a positive integer.")

    # Assign each token its corresponding frame index.
    #
    # Example:
    # n_frames = 3, per_frame = 2
    # frame_ids = [0, 0, 1, 1, 2, 2]
    frame_ids = torch.arange(n_frames).repeat_interleave(per_frame)

    # Row i represents the query token's frame.
    # Column j represents the key token's frame.
    #
    # Attention is permitted when the key token's frame
    # is not later than the query token's frame.
    mask = frame_ids.unsqueeze(0) <= frame_ids.unsqueeze(1)

    return mask


class TemporalBlock(nn.Module):
    """
    Pre-norm causal transformer block.

    The block consists of:
        1. LayerNorm followed by multi-head self-attention.
        2. A residual connection.
        3. LayerNorm followed by a two-layer MLP.
        4. Another residual connection.

    Attention is causal at the frame level, allowing tokens to
    attend to their own frame and all preceding frames.

    Input:
        x: Tensor of shape (B, N, dim).

    Output:
        Tensor of shape (B, N, dim).
    """

    def __init__(self, dim, n_heads):
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")

        if n_heads <= 0:
            raise ValueError("n_heads must be positive.")

        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads.")

        # Store the transformer configuration.
        self.dim = dim
        self.n_heads = n_heads

        # Dimension of each individual attention head.
        self.head_dim = dim // n_heads

        # 1. First pre-attention normalization.
        self.norm1 = nn.LayerNorm(dim)

        # 2. Combined query, key, and value projection.
        self.qkv = nn.Linear(dim, 3 * dim)

        # 3. Output projection following multi-head attention.
        self.proj = nn.Linear(dim, dim)

        # 4. Second pre-MLP normalization.
        self.norm2 = nn.LayerNorm(dim)

        # 5. First MLP projection.
        self.fc1 = nn.Linear(dim, 2 * dim)

        # 6. Second MLP projection.
        self.fc2 = nn.Linear(2 * dim, dim)

    def forward(self, x, per_frame=1):
        """
        Apply frame-causal multi-head attention and a residual MLP.

        Args:
            x: Input tokens of shape (B, N, dim).
            per_frame: Number of consecutive tokens belonging
                       to each frame.

        Returns:
            Output tokens of shape (B, N, dim).
        """

        # -----------------------------------------------------
        # 1. Validate the input.
        # -----------------------------------------------------

        if x.ndim != 3:
            raise ValueError("x must have shape (B, N, dim).")

        B, N, D = x.shape

        if D != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, got {D}."
            )

        if N == 0:
            raise ValueError("The token sequence must not be empty.")

        if not isinstance(per_frame, int) or per_frame <= 0:
            raise ValueError("per_frame must be a positive integer.")

        if N % per_frame != 0:
            raise ValueError(
                "The number of tokens must be divisible by per_frame."
            )

        # Number of frames represented by the token sequence.
        n_frames = N // per_frame

        # -----------------------------------------------------
        # 2. Multi-head causal self-attention.
        # -----------------------------------------------------

        # Pre-normalize and generate queries, keys, and values.
        #
        # qkv shape: (B, N, 3 * dim)
        qkv = self.qkv(self.norm1(x))

        # Split into query, key, and value tensors.
        q, k, v = qkv.chunk(3, dim=-1)

        # Separate the attention heads.
        #
        # Each tensor changes from:
        # (B, N, dim) -> (B, n_heads, N, head_dim)
        q = q.reshape(
            B, N, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, N, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, N, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Calculate scaled dot-product attention scores.
        #
        # scores shape: (B, n_heads, N, N)
        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) * (self.head_dim ** -0.5)

        # Construct the frame-level causal mask.
        # Move it to the same device as the input tensor.
        mask = frame_causal_mask(
            n_frames,
            per_frame,
        ).to(device=x.device)

        # Block attention to future frames by assigning
        # negative infinity to their attention scores.
        scores = scores.masked_fill(
            ~mask.unsqueeze(0).unsqueeze(0),
            float("-inf"),
        )

        # Normalize attention scores across the key dimension.
        attention = torch.softmax(scores, dim=-1)

        # Calculate the weighted sum of value vectors.
        #
        # Shape: (B, n_heads, N, head_dim)
        out = torch.matmul(attention, v)

        # Combine the attention heads.
        #
        # Shape: (B, N, dim)
        out = out.transpose(1, 2).contiguous().reshape(
            B, N, self.dim
        )

        # Apply the output projection and residual connection.
        x = x + self.proj(out)

        # -----------------------------------------------------
        # 3. Feed-forward MLP with residual connection.
        # -----------------------------------------------------

        # Apply the second normalization, two-layer MLP,
        # and GELU activation.
        mlp_out = self.fc2(
            F.gelu(
                self.fc1(self.norm2(x))
            )
        )

        # Second residual connection.
        x = x + mlp_out

        return x

# Step 6 - DrivingPolicy
class DrivingPolicy(nn.Module):
    """
    End-to-end driving policy combining a frame encoder,
    causal temporal transformer, and multiple prediction heads.

    Inputs:
        frames: (B, T, 1, 16, 32)
        lookahead: (B, 2)
        speed: (B, T)

    Outputs:
        plan_mu:      (B, T, n_plan, 6)
        plan_log_b:   (B, T, n_plan, 6)
        lane_mu:      (B, T, 2, 6)
        lane_log_b:   (B, T, 2, 6)
        lane_logit:   (B, T, 2)
        action_mu:    (B, T, 2)
        action_log_b: (B, T, 2)
        recon:        (B, T, 1, 16, 32)
        feat:         (B, T, dim)
    """

    def __init__(
        self,
        dim=32,
        grid=(1, 1),
        depth=4,
        n_heads=8,
        n_frames=10,
        n_plan=33,
    ):
        super().__init__()

        grid = tuple(grid)

        if len(grid) != 2 or any(g <= 0 for g in grid):
            raise ValueError("grid must contain two positive dimensions.")

        if dim <= 0 or n_heads <= 0 or depth < 0:
            raise ValueError("Invalid model configuration.")

        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads.")

        if n_frames <= 0 or n_plan <= 0:
            raise ValueError("n_frames and n_plan must be positive.")

        # Store model configuration.
        self.dim = dim
        self.n_frames = n_frames
        self.n_plan = n_plan
        self.per_frame = grid[0] * grid[1]

        # 1. Visual frame encoder.
        self.encoder = FrameEncoder(dim, grid)

        # 2. Temporal and conditioning embeddings.
        self.time_embed = nn.Parameter(
            0.02 * torch.randn(n_frames, dim)
        )

        self.lookahead_embed = nn.Linear(2, dim)
        self.speed_embed = nn.Linear(1, dim)

        # 3. Causal temporal transformer blocks.
        self.blocks = nn.ModuleList([
            TemporalBlock(dim, n_heads)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

        # 4. Prediction heads.
        self.plan_head = nn.Linear(
            dim,
            n_plan * 6 * 2,
        )

        self.lane_head = nn.Linear(
            dim,
            2 * 6 * 2 + 2,
        )

        self.action_head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

        self.unvision = nn.Linear(
            dim,
            16 * 32,
        )

        # 5. Plan normalization buffers.
        self.register_buffer(
            "plan_mean",
            torch.zeros(n_plan, 6),
        )

        self.register_buffer(
            "plan_std",
            torch.ones(n_plan, 6),
        )

        # 6. Default lane geometry.
        self.register_buffer(
            "lane_mean",
            torch.tensor([
                [1.85] * 6,
                [-1.85] * 6,
            ], dtype=torch.float32),
        )

    def set_plan_stats(self, plan):
        """
        Calculate and store plan-label normalization statistics.

        All leading dimensions are flattened before calculating
        statistics independently for each plan point and channel.

        The standard deviation uses PyTorch's default sample
        standard deviation (correction=1), matching the project's
        label-statistics convention.

        Args:
            plan: Tensor of shape (..., n_plan, 6).
        """

        if plan.ndim < 2 or tuple(plan.shape[-2:]) != (
            self.n_plan, 6
        ):
            raise ValueError(
                f"plan must have trailing shape ({self.n_plan}, 6)."
            )

        if not plan.is_floating_point():
            raise ValueError("plan must be a floating-point tensor.")

        # Flatten all leading dimensions into one observation dimension.
        # Shape: (number_of_observations, n_plan, 6).
        flat_plan = plan.reshape(-1, self.n_plan, 6)

        # Calculate the mean over all observations.
        mean = flat_plan.mean(dim=0)

        # Calculate sample standard deviation.
        # IMPORTANT: Keep the default correction=1.
        if flat_plan.shape[0] > 1:
            std = flat_plan.std(dim=0)
        else:
            std = torch.zeros_like(mean)

        # Prevent zero or excessively small standard deviations.
        std = std.clamp_min(0.001)

        # Update buffers without tracking gradients.
        with torch.no_grad():
            self.plan_mean.copy_(mean)
            self.plan_std.copy_(std)

    def forward(self, frames, lookahead, speed):
        """
        Process camera frames and generate per-frame driving predictions.

        Args:
            frames: (B, T, 1, 16, 32)
            lookahead: (B, 2)
            speed: (B, T)

        Returns:
            Dictionary containing plan, lane, action, reconstruction,
            and temporal feature predictions.
        """

        # -----------------------------------------------------
        # 1. Validate inputs.
        # -----------------------------------------------------

        if frames.ndim != 5:
            raise ValueError(
                "frames must have shape (B, T, 1, 16, 32)."
            )

        B, T, C, H, W = frames.shape

        if T == 0 or T > self.n_frames:
            raise ValueError(
                f"T must be between 1 and {self.n_frames}."
            )

        if (C, H, W) != (1, 16, 32):
            raise ValueError(
                "Expected frames with shape (B, T, 1, 16, 32)."
            )

        if lookahead.shape != (B, 2):
            raise ValueError("lookahead must have shape (B, 2).")

        if speed.shape != (B, T):
            raise ValueError("speed must have shape (B, T).")

        # -----------------------------------------------------
        # 2. Encode camera frames.
        # -----------------------------------------------------

        flat_frames = frames.reshape(
            B * T,
            C,
            H,
            W,
        )

        tok = self.encoder(flat_frames)

        P = self.per_frame

        tok = tok.reshape(
            B,
            T,
            P,
            self.dim,
        )

        # Preserve original frame tokens for reconstruction.
        recon_tokens = tok

        # -----------------------------------------------------
        # 3. Add temporal and conditioning embeddings.
        # -----------------------------------------------------

        time_emb = self.time_embed[:T].view(
            1, T, 1, self.dim
        )

        lookahead_emb = self.lookahead_embed(
            lookahead
        ).view(
            B, 1, 1, self.dim
        )

        speed_emb = self.speed_embed(
            (speed / 20.0).unsqueeze(-1)
        ).unsqueeze(2)

        x = (
            tok
            + time_emb
            + lookahead_emb
            + speed_emb
        )

        # -----------------------------------------------------
        # 4. Apply causal temporal transformer.
        # -----------------------------------------------------

        x = x.reshape(
            B,
            T * P,
            self.dim,
        )

        for block in self.blocks:
            x = block(x, per_frame=P)

        x = self.norm(x)

        x = x.reshape(
            B,
            T,
            P,
            self.dim,
        )

        # Aggregate spatial tokens into one feature per frame.
        feat = x.mean(dim=2)

        # -----------------------------------------------------
        # 5. Plan prediction head.
        # -----------------------------------------------------

        h = self.plan_head(feat).reshape(
            B,
            T,
            self.n_plan,
            6,
            2,
        )

        # Denormalize plan means.
        plan_mu = (
            self.plan_mean
            + self.plan_std * h[..., 0]
        )

        # Convert normalized log-scales into original units.
        plan_log_b = (
            h[..., 1]
            + torch.log(self.plan_std)
        )

        # -----------------------------------------------------
        # 6. Lane prediction head.
        # -----------------------------------------------------

        g = self.lane_head(feat)

        lane_params = g[..., :24].reshape(
            B,
            T,
            2,
            6,
            2,
        )

        lane_mu = (
            self.lane_mean
            + lane_params[..., 0]
        )

        lane_log_b = lane_params[..., 1]

        lane_logit = g[..., 24:]

        # -----------------------------------------------------
        # 7. Action prediction head.
        # -----------------------------------------------------

        u = self.action_head(feat)

        action_mu = u[..., :2]
        action_log_b = u[..., 2:]

        # -----------------------------------------------------
        # 8. Unvision reconstruction head.
        # -----------------------------------------------------

        recon = self.unvision(
            recon_tokens.mean(dim=2)
        ).reshape(
            B,
            T,
            1,
            16,
            32,
        )

        # -----------------------------------------------------
        # 9. Return predictions.
        # -----------------------------------------------------

        return {
            "plan_mu": plan_mu,
            "plan_log_b": plan_log_b,
            "lane_mu": lane_mu,
            "lane_log_b": lane_log_b,
            "lane_logit": lane_logit,
            "action_mu": action_mu,
            "action_log_b": action_log_b,
            "recon": recon,
            "feat": feat,
        }

# Step 7 - laplace_nll
def laplace_nll(y, mu, log_b, weight=None, log_b_range=(-5.0, 5.0)):
    """
    Calculate the negative log-likelihood of targets under
    predicted Laplace distributions.

    The element-wise loss is:

        L = |y - mu| / b + log(b)

    where:
        y     = target values
        mu    = predicted means
        log_b = predicted logarithm of the Laplace scale
        b     = exp(log_b)

    Predicted log-scales are clamped to the specified range.

    Args:
        y: Target tensor.
        mu: Predicted mean tensor, same shape as y.
        log_b: Predicted log-scale tensor, same shape as y.
        weight: Optional non-negative weights broadcastable to
                the shape of the loss tensor.
        log_b_range: Minimum and maximum allowed log-scale values.

    Returns:
        Scalar tensor containing the mean or weighted mean
        negative log-likelihood.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if y.shape != mu.shape or y.shape != log_b.shape:
        raise ValueError(
            "y, mu, and log_b must have the same shape."
        )

    if not (y.is_floating_point()
            and mu.is_floating_point()
            and log_b.is_floating_point()):
        raise TypeError(
            "y, mu, and log_b must be floating-point tensors."
        )

    if len(log_b_range) != 2:
        raise ValueError("log_b_range must contain two values.")

    lower, upper = log_b_range

    if lower > upper:
        raise ValueError(
            "The lower log-scale bound cannot exceed the upper bound."
        )

    # ---------------------------------------------------------
    # 2. Clamp predicted log-scales.
    # ---------------------------------------------------------

    log_b = log_b.clamp(
        min=lower,
        max=upper,
    )

    # ---------------------------------------------------------
    # 3. Calculate the element-wise Laplace negative
    #    log-likelihood.
    # ---------------------------------------------------------

    # Laplace scale parameter.
    # b = exp(log_b)
    #
    # Therefore:
    # |y - mu| / b = |y - mu| * exp(-log_b)

    loss = (
        torch.abs(y - mu) * torch.exp(-log_b)
        + log_b
    )

    # ---------------------------------------------------------
    # 4. Calculate the ordinary mean loss when no weights
    #    are provided.
    # ---------------------------------------------------------

    if weight is None:
        return loss.mean()

    # ---------------------------------------------------------
    # 5. Calculate the weighted mean loss.
    # ---------------------------------------------------------

    # Move weights to the loss tensor's device and dtype.
    weight = weight.to(
        device=loss.device,
        dtype=loss.dtype,
    )

    # Expand weights to match the complete loss shape.
    # For example, (B, 1) can broadcast over (B, 6).
    weight = torch.broadcast_to(
        weight,
        loss.shape,
    )

    # Weighted sum of element-wise losses.
    weighted_loss = (weight * loss).sum()

    # Sum of all element-wise weights.
    weight_sum = weight.sum()

    # Prevent division by zero when all weights are zero.
    denominator = weight_sum.clamp_min(1e-8)

    # Return the weighted mean.
    return weighted_loss / denominator

# Step 8 - pretrain_loss
def pretrain_loss(out, batch, weights=None):
    """
    Compute the weighted pre-training objective for the driving policy.

    Loss components:
        1. Plan: Laplace negative log-likelihood.
        2. Lane: Masked Laplace negative log-likelihood.
        3. Lane probability: Masked binary cross-entropy with logits.
        4. Action: Laplace negative log-likelihood.
        5. Unvision: 25 times the reconstruction mean squared error.

    Lane geometry is supervised only when both the segment has
    lane labels and the corresponding lane line is present.

    Lane-presence classification is supervised whenever the segment
    has lane labels, including when an individual line is absent.

    Terms with zero weight are skipped entirely, including access
    to their corresponding batch targets.

    Args:
        out: Dictionary of predictions from DrivingPolicy.
        batch: Dictionary of training targets.
        weights: Optional dictionary overriding default loss weights.

    Returns:
        total:
            Scalar tensor containing the weighted sum of losses.

        parts:
            Dictionary of computed, unweighted loss values as floats.
    """

    # ---------------------------------------------------------
    # 1. Initialize default loss weights.
    # ---------------------------------------------------------

    loss_weights = {
        "plan": 1.0,
        "lane": 1.0,
        "lane_prob": 1.0,
        "action": 1.0,
        "unvision": 1.0,
    }

    if weights is not None:
        loss_weights.update(weights)

    # Store individual unweighted loss values.
    parts = {}

    # Initialize lazily rather than depending on out["feat"].
    # This also supports standalone prediction dictionaries.
    total = None

    # ---------------------------------------------------------
    # 2. Plan prediction loss.
    # ---------------------------------------------------------

    if loss_weights["plan"] != 0:
        plan_loss = laplace_nll(
            batch["plan"],
            out["plan_mu"],
            out["plan_log_b"],
        )

        parts["plan"] = float(plan_loss.detach().item())

        total = loss_weights["plan"] * plan_loss

    # ---------------------------------------------------------
    # 3. Lane geometry loss.
    # ---------------------------------------------------------

    if loss_weights["lane"] != 0:

        # Convert masks to the prediction device and dtype.
        has_lane = batch["has_lane"].to(
            device=out["lane_mu"].device,
            dtype=out["lane_mu"].dtype,
        )

        lane_present = batch["lane_present"].to(
            device=out["lane_mu"].device,
            dtype=out["lane_mu"].dtype,
        )

        # Both conditions must hold for a valid geometric target:
        #   has_lane: the segment contains lane labels.
        #   lane_present: the individual lane line exists.
        #
        # Shape: (..., 2, 1), broadcasting across six distances.

        lane_weight = (
            has_lane.unsqueeze(-1) * lane_present
        ).unsqueeze(-1)

        lane_loss = laplace_nll(
            batch["lane"],
            out["lane_mu"],
            out["lane_log_b"],
            weight=lane_weight,
        )

        parts["lane"] = float(lane_loss.detach().item())

        weighted_lane_loss = loss_weights["lane"] * lane_loss

        if total is None:
            total = weighted_lane_loss
        else:
            total = total + weighted_lane_loss

    # ---------------------------------------------------------
    # 4. Lane-presence probability loss.
    # ---------------------------------------------------------

    if loss_weights["lane_prob"] != 0:

        # Convert targets to the same device and dtype as logits.
        lane_targets = batch["lane_present"].to(
            device=out["lane_logit"].device,
            dtype=out["lane_logit"].dtype,
        )

        has_lane_mask = batch["has_lane"].to(
            device=out["lane_logit"].device,
            dtype=out["lane_logit"].dtype,
        )

        # Calculate unreduced binary cross-entropy.
        # One classification loss per lane line.
        lane_prob_elementwise = F.binary_cross_entropy_with_logits(
            out["lane_logit"],
            lane_targets,
            reduction="none",
        )

        # Expand the segment mask across both lane lines.
        # This ensures that the denominator counts valid
        # lane-line labels rather than just valid segments.
        lane_prob_weight = has_lane_mask.unsqueeze(-1).expand_as(
            lane_prob_elementwise
        )

        # Weighted mean over valid lane-presence labels.
        lane_prob_loss = (
            (lane_prob_elementwise * lane_prob_weight).sum()
            / lane_prob_weight.sum().clamp_min(1e-8)
        )

        parts["lane_prob"] = float(
            lane_prob_loss.detach().item()
        )

        weighted_lane_prob_loss = (
            loss_weights["lane_prob"] * lane_prob_loss
        )

        if total is None:
            total = weighted_lane_prob_loss
        else:
            total = total + weighted_lane_prob_loss

    # ---------------------------------------------------------
    # 5. Action prediction loss.
    # ---------------------------------------------------------

    if loss_weights["action"] != 0:

        action_loss = laplace_nll(
            batch["action"],
            out["action_mu"],
            out["action_log_b"],
        )

        parts["action"] = float(action_loss.detach().item())

        weighted_action_loss = loss_weights["action"] * action_loss

        if total is None:
            total = weighted_action_loss
        else:
            total = total + weighted_action_loss

    # ---------------------------------------------------------
    # 6. Unvision reconstruction loss.
    # ---------------------------------------------------------

    if loss_weights["unvision"] != 0:

        # Reconstruction objective: 25 times pixel-wise MSE.
        unvision_loss = 25.0 * F.mse_loss(
            out["recon"],
            batch["frames"],
        )

        parts["unvision"] = float(
            unvision_loss.detach().item()
        )

        weighted_unvision_loss = (
            loss_weights["unvision"] * unvision_loss
        )

        if total is None:
            total = weighted_unvision_loss
        else:
            total = total + weighted_unvision_loss

    # ---------------------------------------------------------
    # 7. Handle the case where every loss is disabled.
    # ---------------------------------------------------------

    if total is None:
        # Return a differentiable zero without requiring a
        # particular output key such as "feat".
        reference = next(
            (
                value
                for value in out.values()
                if isinstance(value, torch.Tensor)
            ),
            None,
        )

        if reference is None:
            raise ValueError(
                "out must contain at least one tensor."
            )

        total = reference.sum() * 0.0

    # ---------------------------------------------------------
    # 8. Return total loss and individual loss components.
    # ---------------------------------------------------------

    return total, parts

# Step 9 - pretrain
import math


def window_batch(data, n_idx, k_idx, n_frames=10):
    """
    Extract consecutive training windows from recorded drives.

    For each selected drive n and ending frame k, the window
    contains frames:

        k - n_frames + 1, ..., k

    Frames are returned in chronological order.

    Args:
        data: Dictionary containing recorded frames, speeds,
              and optional training labels.
        n_idx: Long tensor of shape (B,), containing drive indices.
        k_idx: Long tensor of shape (B,), containing ending frame indices.
        n_frames: Number of consecutive frames per window.

    Returns:
        Dictionary containing:
            frames:       (B, T, 1, 16, 32)
            speed:        (B, T)
            plan:         (B, T, 33, 6), if available
            lane:         (B, T, 2, 6), if available
            lane_present: (B, T, 2), if available
            has_lane:     (B, T), if available
            lookahead:    (B, 2), if available
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")

    if "frames" not in data or "speed" not in data:
        raise ValueError("data must contain frames and speed.")

    frames = data["frames"]
    speed = data["speed"]

    if frames.ndim != 5:
        raise ValueError(
            "data['frames'] must have shape (N, L, 1, 16, 32)."
        )

    if speed.ndim != 2:
        raise ValueError(
            "data['speed'] must have shape (N, L)."
        )

    N, L = speed.shape

    if frames.shape[:2] != (N, L):
        raise ValueError("frames and speed must share their first two dimensions.")

    if n_idx.ndim != 1 or k_idx.ndim != 1:
        raise ValueError("n_idx and k_idx must be one-dimensional.")

    if n_idx.shape != k_idx.shape:
        raise ValueError("n_idx and k_idx must have matching shapes.")

    # Move indices to the data device.
    device = frames.device

    n_idx = n_idx.to(device=device, dtype=torch.long)
    k_idx = k_idx.to(device=device, dtype=torch.long)

    B = n_idx.shape[0]

    if torch.any(n_idx < 0) or torch.any(n_idx >= N):
        raise ValueError("Drive indices are out of range.")

    if torch.any(k_idx < n_frames - 1) or torch.any(k_idx >= L):
        raise ValueError("Window-ending frame indices are out of range.")

    # ---------------------------------------------------------
    # 2. Construct chronological window indices.
    # ---------------------------------------------------------

    # Relative frame positions:
    # [0, 1, ..., n_frames - 1]
    offsets = torch.arange(
        n_frames,
        device=device,
    )

    # Each window starts at k - n_frames + 1.
    #
    # Resulting shape: (B, T).
    frame_idx = (
        k_idx.unsqueeze(1)
        - n_frames
        + 1
        + offsets.unsqueeze(0)
    )

    # Broadcast drive indices across the temporal dimension.
    drive_idx = n_idx.unsqueeze(1)

    # ---------------------------------------------------------
    # 3. Extract camera frames and speeds.
    # ---------------------------------------------------------

    batch = {
        "frames": frames[drive_idx, frame_idx],
        "speed": speed[drive_idx, frame_idx],
    }

    # ---------------------------------------------------------
    # 4. Extract optional per-frame training labels.
    # ---------------------------------------------------------

    if "plan" in data:
        batch["plan"] = data["plan"][drive_idx, frame_idx]

    if "lane" in data:
        batch["lane"] = data["lane"][drive_idx, frame_idx]

    # ---------------------------------------------------------
    # 5. Repeat drive-level lane metadata for every frame.
    # ---------------------------------------------------------

    if "lane_present" in data:
        selected = data["lane_present"][n_idx]

        batch["lane_present"] = selected.unsqueeze(1).expand(
            B,
            n_frames,
            selected.shape[-1],
        )

    if "has_lane" in data:
        selected = data["has_lane"][n_idx]

        batch["has_lane"] = selected.unsqueeze(1).expand(
            B,
            n_frames,
        )

    # ---------------------------------------------------------
    # 6. Extract optional drive-level lookahead values.
    # ---------------------------------------------------------

    if "lookahead" in data:
        batch["lookahead"] = data["lookahead"][n_idx]

    return batch


def sample_windows(data, batch_size, n_frames, generator=None):
    """
    Randomly sample drives and valid ending frames.

    Drives are sampled uniformly. For each selected drive,
    the ending frame is sampled uniformly from:

        n_frames - 1, ..., K - 1

    K is the number of available plan frames when plan labels
    exist, otherwise it is the number of recorded frames.

    Args:
        data: Recorded-drive dictionary.
        batch_size: Number of windows to sample.
        n_frames: Number of frames in each window.
        generator: Optional PyTorch random number generator.

    Returns:
        n_idx: Long tensor of shape (B,) containing drive indices.
        k_idx: Long tensor of shape (B,) containing ending frame indices.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")

    # Number of recorded drives.
    N = data["frames"].shape[0]

    # Available ending frames.
    # Plan labels may cover fewer frames than the original recording.
    if "plan" in data:
        K = data["plan"].shape[1]
    else:
        K = data["frames"].shape[1]

    if N <= 0:
        raise ValueError("No recorded drives are available.")

    if K < n_frames:
        raise ValueError(
            "Not enough available frames to construct a training window."
        )

    # Sample drives uniformly.
    n_idx = torch.randint(
        low=0,
        high=N,
        size=(batch_size,),
        generator=generator,
    )

    # Sample valid ending frames uniformly.
    k_idx = torch.randint(
        low=n_frames - 1,
        high=K,
        size=(batch_size,),
        generator=generator,
    )

    return n_idx, k_idx


def actions_for(plan, lookahead):
    """
    Generate action targets for every frame's future plan.

    Each frame has its own predicted future trajectory, but all
    frames belonging to the same drive window share the same
    steering and acceleration lookahead times.

    Args:
        plan: Tensor of shape (B, T, 33, 6).
        lookahead: Tensor of shape (B, 2), containing:
                   column 0: steering lookahead time.
                   column 1: acceleration lookahead time.

    Returns:
        Action targets of shape (B, T, 2), containing:
            column 0: lateral acceleration.
            column 1: longitudinal acceleration.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if plan.ndim != 4 or plan.shape[-1] != 6:
        raise ValueError(
            "plan must have shape (B, T, n_plan, 6)."
        )

    B, T, n_plan, _ = plan.shape

    if lookahead.shape != (B, 2):
        raise ValueError(
            "lookahead must have shape (B, 2)."
        )

    if T == 0:
        raise ValueError("The temporal dimension must not be empty.")

    # ---------------------------------------------------------
    # 2. Flatten the batch and temporal dimensions.
    # ---------------------------------------------------------

    # Each frame's plan is treated as an independent plan.
    #
    # (B, T, n_plan, 6) -> (B*T, n_plan, 6)
    flat_plan = plan.reshape(
        B * T,
        n_plan,
        6,
    )

    # Repeat each drive's lookahead times for all its frames.
    #
    # (B, 2) -> (B, T, 2) -> (B*T, 2)
    flat_lookahead = lookahead.to(
        device=plan.device,
        dtype=plan.dtype,
    ).unsqueeze(1).expand(
        B,
        T,
        2,
    ).reshape(
        B * T,
        2,
    )

    # ---------------------------------------------------------
    # 3. Convert plans into action targets.
    # ---------------------------------------------------------

    actions = plan_to_action(
        flat_plan,
        flat_lookahead[:, 0],
        flat_lookahead[:, 1],
    )

    # Restore batch and temporal dimensions.
    return actions.reshape(B, T, 2)


def pretrain(
    policy,
    data,
    steps,
    batch_size=32,
    lr=0.003,
    lookahead=(0.1, 1.0),
    weights=None,
    generator=None,
):
    """
    Train the driving policy through imitation learning.

    Training procedure:
        1. Initialize AdamW optimizer.
        2. Apply cosine learning-rate decay.
        3. Sample random windows from recorded drives.
        4. Extract training batches.
        5. Draw random steering and acceleration lookahead times.
        6. Generate action targets from future plans.
        7. Run the driving policy.
        8. Calculate the weighted pre-training loss.
        9. Backpropagate and clip gradient norms.
       10. Update policy parameters.

    Args:
        policy: DrivingPolicy model.
        data: Recorded-drive dataset.
        steps: Number of training iterations.
        batch_size: Number of windows per iteration.
        lr: Initial learning rate.
        lookahead: (minimum, maximum) random lookahead times.
        weights: Optional pre-training loss weights.
        generator: Optional PyTorch random number generator.

    Returns:
        List of scalar training losses as Python floats.
    """

    # ---------------------------------------------------------
    # 1. Validate training configuration.
    # ---------------------------------------------------------

    if steps < 0:
        raise ValueError("steps cannot be negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if lr <= 0:
        raise ValueError("lr must be positive.")

    if len(lookahead) != 2:
        raise ValueError("lookahead must contain (lo, hi).")

    lo, hi = lookahead

    if lo <= 0 or hi < lo:
        raise ValueError(
            "Lookahead bounds must satisfy 0 < lo <= hi."
        )

    if "plan" not in data:
        raise ValueError(
            "Recorded data must contain plan labels for imitation training."
        )

    # ---------------------------------------------------------
    # 2. Initialize the AdamW optimizer.
    # ---------------------------------------------------------

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=lr,
        weight_decay=0.01,
    )

    # Enable training mode.
    policy.train()

    # Store one scalar loss per training iteration.
    losses = []

    device = data["frames"].device
    dtype = data["frames"].dtype

    # ---------------------------------------------------------
    # 3. Imitation-learning training loop.
    # ---------------------------------------------------------

    for s in range(steps):

        # -----------------------------------------------------
        # 3a. Cosine learning-rate schedule.
        # -----------------------------------------------------

        # Smoothly reduce the learning rate from lr to 0.1 * lr.
        #
        # lr_s = lr * (
        #     0.1 + 0.9 * 0.5 * (1 + cos(pi * s / steps))
        # )

        current_lr = lr * (
            0.1
            + 0.9 * 0.5 * (
                1.0 + math.cos(math.pi * s / steps)
            )
        )

        # Update every optimizer parameter group.
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        # -----------------------------------------------------
        # 3b. Sample training windows.
        # -----------------------------------------------------

        n_idx, k_idx = sample_windows(
            data,
            batch_size,
            policy.n_frames,
            generator=generator,
        )

        batch = window_batch(
            data,
            n_idx,
            k_idx,
            n_frames=policy.n_frames,
        )

        # -----------------------------------------------------
        # 3c. Draw random lookahead times.
        # -----------------------------------------------------

        # One steering and one acceleration lookahead time
        # are sampled independently for each drive window.
        random_values = torch.rand(
            batch_size,
            2,
            generator=generator,
        ).to(
            device=device,
            dtype=dtype,
        )

        look = lo + (hi - lo) * random_values

        # -----------------------------------------------------
        # 3d. Generate action targets from the plan labels.
        # -----------------------------------------------------

        batch["action"] = actions_for(
            batch["plan"],
            look,
        )

        # -----------------------------------------------------
        # 3e. Forward pass through the driving policy.
        # -----------------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        out = policy(
            batch["frames"],
            look,
            batch["speed"],
        )

        # -----------------------------------------------------
        # 3f. Calculate the weighted pre-training loss.
        # -----------------------------------------------------

        loss, parts = pretrain_loss(
            out,
            batch,
            weights=weights,
        )

        # -----------------------------------------------------
        # 3g. Backpropagation.
        # -----------------------------------------------------

        loss.backward()

        # Clip the global gradient norm to 1.0 for stability.
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            max_norm=1.0,
        )

        # -----------------------------------------------------
        # 3h. Update model parameters.
        # -----------------------------------------------------

        optimizer.step()

        # Record the loss as a Python float.
        losses.append(float(loss.detach().item()))

    return losses

# Step 10 - drive
def segment_scores(log):
    """
    Calculate lateral tracking performance across road segments.

    Each road represents one independent segment.

    Metrics:
        mae:
            Mean of the per-segment mean absolute lateral offsets.

        resets:
            Average number of resets per segment.

        adjusted:
            Mean reset-adjusted lateral error, including a penalty
            of 3/26 meters for each reset.

    Args:
        log: Dictionary containing:
            offset: Tensor of shape (n, steps), lateral offsets in meters.
            reset: Tensor of shape (n, steps), reset indicators.

    Returns:
        Dictionary containing Python floats:
            {"mae": ..., "resets": ..., "adjusted": ...}
    """

    # Retrieve logged lateral offsets and reset indicators.
    offset = log["offset"]
    reset = log["reset"]

    if offset.ndim != 2 or reset.shape != offset.shape:
        raise ValueError(
            "offset and reset must have matching shape (n, steps)."
        )

    if offset.shape[0] == 0 or offset.shape[1] == 0:
        raise ValueError("The log must contain at least one segment and step.")

    # Calculate mean absolute lateral offset independently
    # for each road segment.
    segment_mae = offset.abs().mean(dim=1)

    # Calculate total resets independently for each segment.
    segment_resets = reset.to(
        device=offset.device,
        dtype=offset.dtype,
    ).sum(dim=1)

    # Average the individual segment metrics.
    mae = segment_mae.mean()

    resets = segment_resets.mean()

    # Model-card reset adjustment:
    # Each reset adds 3/26 meters to the segment error.
    adjusted = (
        segment_mae + (3.0 / 26.0) * segment_resets
    ).mean()

    return {
        "mae": float(mae.item()),
        "resets": float(resets.item()),
        "adjusted": float(adjusted.item()),
    }


def drive(
    policy,
    roads,
    steps=150,
    lag_noise=0.1,
    action_noise=0.0,
    generator=None,
    record=False,
):
    """
    Run the driving policy in closed-loop simulation.

    The expert first drives the vehicle through a warm-up period
    so that a complete temporal observation window is available.

    Subsequently, the policy predicts lateral and longitudinal
    acceleration commands. Lateral acceleration is converted into
    a curvature command before being passed to the simulator.

    Vehicles that leave their lane are reset.

    Args:
        policy: Trained DrivingPolicy instance.
        roads: Simulator road configuration.
        steps: Number of closed-loop policy steps.
        lag_noise: Multiplicative noise applied to lookahead times.
        action_noise: Optional Gaussian noise applied to policy actions.
        generator: Optional PyTorch random number generator.
        record: Whether to record temporal features and all observations.

    Returns:
        Dictionary containing tensors of shape (n, steps):
            offset
            reset
            acc_lat
            acc_long
            cmd_lat
            cmd_long
            speed
            fc_lat
            fc_long

        Also contains:
            lookahead: (n, 2)

        When record=True, additionally returns:
            feat:   (n, steps + 1, dim)
            frames: (n, n_frames + steps, 1, 16, 32)
            speeds: (n, n_frames + steps)
    """

    # ---------------------------------------------------------
    # 1. Validate configuration.
    # ---------------------------------------------------------

    if steps <= 0:
        raise ValueError("steps must be positive.")

    if lag_noise < 0 or action_noise < 0:
        raise ValueError("Noise levels must be non-negative.")

    n = roads["tau_s"].shape[0]

    if n == 0:
        raise ValueError("At least one road segment is required.")

    T = policy.n_frames

    # ---------------------------------------------------------
    # 2. Initialize the vehicle states.
    # ---------------------------------------------------------

    # Initialize all vehicles at their starting states.
    state = start_state(
        roads,
        generator,
        offset_std=0.0,
    )

    # Store the first camera observation and speed.
    frames = [
        render(roads, state, generator)
    ]

    speeds = [
        state["v"]
    ]

    # ---------------------------------------------------------
    # 3. Expert-driver warm-up.
    # ---------------------------------------------------------

    # Collect enough historical observations for the temporal policy.
    for _ in range(T - 1):

        # Obtain the expert's steering and acceleration commands.
        expert_action = expert_command(
            roads,
            state,
        )

        # Advance the simulator using the expert driver.
        state = world_step(
            roads,
            state,
            *expert_action,
        )

        # Record the updated vehicle observation.
        frames.append(
            render(roads, state, generator)
        )

        speeds.append(state["v"])

    # ---------------------------------------------------------
    # 4. Generate noisy lookahead times.
    # ---------------------------------------------------------

    # Sample multiplicative Gaussian lag noise.
    #
    # tau_s: nominal steering lookahead.
    # tau_a: nominal acceleration lookahead.

    lookahead = torch.stack(
        [
            roads["tau_s"],
            roads["tau_a"],
        ],
        dim=1,
    )

    lookahead = lookahead * (
        1.0
        + lag_noise * torch.randn(
            n,
            2,
            generator=generator,
        )
    )

    # Clamp lookahead times to the valid range.
    lookahead = lookahead.clamp(
        min=0.05,
        max=1.5,
    )

    # ---------------------------------------------------------
    # 5. Prepare policy evaluation and logging.
    # ---------------------------------------------------------

    policy.eval()

    log = {
        "offset": [],
        "reset": [],
        "acc_lat": [],
        "acc_long": [],
        "cmd_lat": [],
        "cmd_long": [],
        "speed": [],
        "fc_lat": [],
        "fc_long": [],
    }

    # Temporal feature records are optional.
    feature_records = []

    # ---------------------------------------------------------
    # 6. Closed-loop simulation.
    # ---------------------------------------------------------

    for _ in range(steps):

        # -----------------------------------------------------
        # 6a. Prepare the last T observations.
        # -----------------------------------------------------

        frame_window = torch.stack(
            frames[-T:],
            dim=1,
        )

        speed_window = torch.stack(
            speeds[-T:],
            dim=1,
        )

        # -----------------------------------------------------
        # 6b. Obtain the policy action without gradients.
        # -----------------------------------------------------

        with torch.no_grad():

            out = policy(
                frame_window,
                lookahead,
                speed_window,
            )

            # The policy predicts [lateral acceleration,
            # longitudinal acceleration] for every frame.
            action = out["action_mu"][:, -1]

            # Optionally add Gaussian exploration noise.
            if action_noise != 0.0:
                action = action + action_noise * torch.randn(
                    n,
                    2,
                    generator=generator,
                )

            # Record the last-frame temporal feature.
            if record:
                feature_records.append(
                    out["feat"][:, -1].detach().clone()
                )

        # -----------------------------------------------------
        # 6c. Convert predicted accelerations into simulator commands.
        # -----------------------------------------------------

        # Current speed, before advancing the simulator.
        v = state["v"]

        # Predicted lateral and longitudinal accelerations.
        cmd_lat = action[:, 0]
        cmd_long = action[:, 1]

        # Convert lateral acceleration into curvature:
        #
        # curvature = lateral_acceleration / max(speed, 3)^2
        #
        # The speed floor avoids division by a very small value.
        curvature = cmd_lat / (
            v.clamp_min(3.0).square()
        )

        # -----------------------------------------------------
        # 6d. Advance the vehicle using the policy's commands.
        # -----------------------------------------------------

        state = world_step(
            roads,
            state,
            curvature,
            cmd_long,
        )

        # Measure actual lateral and longitudinal acceleration.
        acc_lat, acc_long = accel_of(state)

        # Preserve the lateral offset before any lane reset.
        offset = state["e"]

        # -----------------------------------------------------
        # 6e. Reset vehicles that leave their lane.
        # -----------------------------------------------------

        state, was_reset = reset_lane(
            roads,
            state,
        )

        # Obtain the expert's forecast at the updated state.
        fc_lat, fc_long = expert_forecast(
            roads,
            state,
        )

        # -----------------------------------------------------
        # 6f. Record simulation metrics.
        # -----------------------------------------------------

        log["offset"].append(offset)
        log["reset"].append(
            torch.as_tensor(
                was_reset,
                device=offset.device,
                dtype=torch.float32,
            )
        )

        log["acc_lat"].append(acc_lat)
        log["acc_long"].append(acc_long)

        # These are the predicted acceleration commands,
        # including any optional action noise.
        log["cmd_lat"].append(cmd_lat)
        log["cmd_long"].append(cmd_long)

        # Record speed before the simulator step.
        log["speed"].append(v)

        log["fc_lat"].append(fc_lat)
        log["fc_long"].append(fc_long)

        # -----------------------------------------------------
        # 6g. Append the new observation for the next step.
        # -----------------------------------------------------

        frames.append(
            render(roads, state, generator)
        )

        speeds.append(
            state["v"]
        )

    # ---------------------------------------------------------
    # 7. Convert logged lists into tensors.
    # ---------------------------------------------------------

    result = {
        key: torch.stack(values, dim=1)
        for key, values in log.items()
    }

    result["lookahead"] = lookahead

    # ---------------------------------------------------------
    # 8. Optionally record features and all observations.
    # ---------------------------------------------------------

    if record:

        # One final forward pass after the last policy step
        # supplies the additional terminal temporal feature.

        final_frames = torch.stack(
            frames[-T:],
            dim=1,
        )

        final_speeds = torch.stack(
            speeds[-T:],
            dim=1,
        )

        with torch.no_grad():

            final_out = policy(
                final_frames,
                lookahead,
                final_speeds,
            )

            feature_records.append(
                final_out["feat"][:, -1].detach().clone()
            )

        # Stack every recorded last-frame feature.
        # Shape: (n, steps + 1, dim)
        result["feat"] = torch.stack(
            feature_records,
            dim=1,
        )

        # Record every camera observation.
        # Shape: (n, T + steps, 1, 16, 32)
        result["frames"] = torch.stack(
            frames,
            dim=1,
        )

        # Record every speed observation.
        # Shape: (n, T + steps)
        result["speeds"] = torch.stack(
            speeds,
            dim=1,
        )

    return result

# Step 11 - reward_terms
def reward_terms(acc_lat, acc_long, fc_lat, fc_long, delay=3):
    """
    Calculate the post-training reward using delayed expert forecasts.

    For each time step t >= delay:

        e_lat  = |acc_lat[t]  - fc_lat[t - delay]|
        e_long = |acc_long[t] - fc_long[t - delay]|

        reward = max(0, 3 - e_lat - e_long)

    For the first `delay` steps, no reference forecast is available,
    so the reward is NaN.

    Args:
        acc_lat: Actual lateral accelerations, shape (n, T).
        acc_long: Actual longitudinal accelerations, shape (n, T).
        fc_lat: Expert lateral forecasts, shape (n, T).
        fc_long: Expert longitudinal forecasts, shape (n, T).
        delay: Number of time steps by which the forecast is delayed.

    Returns:
        Reward tensor of shape (n, T).
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if not (
        acc_lat.shape
        == acc_long.shape
        == fc_lat.shape
        == fc_long.shape
    ):
        raise ValueError(
            "All acceleration and forecast tensors must have matching shapes."
        )

    if acc_lat.ndim != 2:
        raise ValueError(
            "All inputs must have shape (n, T)."
        )

    if not isinstance(delay, int) or delay < 0:
        raise ValueError("delay must be a non-negative integer.")

    if delay == 0:
        if acc_lat.device != acc_long.device or acc_lat.device != fc_lat.device or acc_lat.device != fc_long.device:
            raise ValueError("All inputs must be on the same device.")

    else:
        if not (
            acc_lat.device == acc_long.device
            == fc_lat.device == fc_long.device
        ):
            raise ValueError("All inputs must be on the same device.")

    # ---------------------------------------------------------
    # 2. Initialize rewards with NaN.
    # ---------------------------------------------------------

    # The first `delay` steps do not have a corresponding
    # earlier expert forecast.
    reward = torch.full_like(
        acc_lat,
        float("nan"),
    )

    # ---------------------------------------------------------
    # 3. Calculate rewards where a reference forecast exists.
    # ---------------------------------------------------------

    T = acc_lat.shape[1]

    if delay < T:

        # Actual accelerations at time t.
        actual_lat = acc_lat[:, delay:]
        actual_long = acc_long[:, delay:]

        # Expert forecasts from time t - delay.
        reference_lat = fc_lat[:, :T - delay]
        reference_long = fc_long[:, :T - delay]

        # Absolute lateral and longitudinal tracking errors.
        e_lat = torch.abs(
            actual_lat - reference_lat
        )

        e_long = torch.abs(
            actual_long - reference_long
        )

        # Reward:
        # r = max(0, 3 - e_lat - e_long)
        #
        # Clamp the reward to a minimum of zero.
        valid_reward = torch.clamp(
            3.0 - e_lat - e_long,
            min=0.0,
        )

        reward[:, delay:] = valid_reward

    return reward


def smoothness_cost(
    cmd_lat,
    cmd_long,
    prev_lat,
    prev_long,
    speed,
    dt=0.2,
):
    """
    Calculate the element-wise driving smoothness penalty.

    The penalty combines:
        1. Lateral jerk penalty.
        2. Longitudinal jerk penalty.
        3. Curvature-rate penalty.

    Mathematical definition:

        j_lat  = (cmd_lat - prev_lat) / dt
        j_long = (cmd_long - prev_long) / dt

        kappa_dot =
            (cmd_lat - prev_lat) /
            (max(speed, 3)^2 * dt)

        cost =
            0.15 * j_lat^2
          + 0.05 * j_long^2
          + 20 * kappa_dot^2

    Args:
        cmd_lat: Current lateral acceleration command.
        cmd_long: Current longitudinal acceleration command.
        prev_lat: Previous lateral acceleration command.
        prev_long: Previous longitudinal acceleration command.
        speed: Vehicle speed.
        dt: Time interval between commands, in seconds.

    Returns:
        Element-wise smoothness cost tensor with the same shape
        as the input tensors.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs.
    # ---------------------------------------------------------

    if not (
        cmd_lat.shape
        == cmd_long.shape
        == prev_lat.shape
        == prev_long.shape
        == speed.shape
    ):
        raise ValueError(
            "All inputs must have matching shapes."
        )

    if not (
        cmd_lat.device == cmd_long.device
        == prev_lat.device == prev_long.device
        == speed.device
    ):
        raise ValueError(
            "All inputs must be on the same device."
        )

    if dt <= 0:
        raise ValueError("dt must be positive.")

    # ---------------------------------------------------------
    # 2. Calculate lateral and longitudinal jerk.
    # ---------------------------------------------------------

    j_lat = (
        cmd_lat - prev_lat
    ) / dt

    j_long = (
        cmd_long - prev_long
    ) / dt

    # ---------------------------------------------------------
    # 3. Calculate the rate of change of commanded curvature.
    # ---------------------------------------------------------

    # Curvature = lateral acceleration / speed^2.
    #
    # Use a minimum speed of 3 m/s to avoid numerical instability.
    safe_speed = speed.clamp_min(3.0)

    kappa_dot = (
        cmd_lat - prev_lat
    ) / (
        safe_speed.square() * dt
    )

    # ---------------------------------------------------------
    # 4. Calculate the weighted smoothness penalty.
    # ---------------------------------------------------------

    cost = (
        0.15 * j_lat.square()
        + 0.05 * j_long.square()
        + 20.0 * kappa_dot.square()
    )

    return cost

# Step 12 - td3_update
class Critic(nn.Module):
    """
    Twin-critic network component for TD3.

    Estimates the Q-value of a state-action pair by concatenating
    the temporal feature representation and the driving action.

    Args:
        feat_dim: Dimension of the temporal feature vector.
        hidden: Hidden-layer dimension.

    Input:
        feat: Tensor of shape (B, feat_dim).
        action: Tensor of shape (B, 2).

    Output:
        Q-values of shape (B,).
    """

    def __init__(self, feat_dim, hidden=64):
        super().__init__()

        if feat_dim <= 0 or hidden <= 0:
            raise ValueError("feat_dim and hidden must be positive.")

        # The critic receives the state features and two action values.
        self.net = nn.Sequential(
            nn.Linear(feat_dim + 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat, action):
        """
        Estimate Q-values for the given state-action pairs.

        Args:
            feat: State features, shape (B, feat_dim).
            action: Driving actions, shape (B, 2).

        Returns:
            Q-values, shape (B,).
        """

        if feat.ndim != 2 or action.ndim != 2:
            raise ValueError(
                "feat and action must both be two-dimensional."
            )

        if feat.shape[0] != action.shape[0]:
            raise ValueError(
                "feat and action must have the same batch size."
            )

        if action.shape[-1] != 2:
            raise ValueError("action must have shape (B, 2).")

        # Concatenate state features and action values.
        x = torch.cat(
            [feat, action],
            dim=-1,
        )

        # Predict one Q-value per batch element.
        return self.net(x).squeeze(-1)


def soft_update(target, source, tau):
    """
    Perform a Polyak soft update of target-network parameters.

    Update rule:

        target = (1 - tau) * target + tau * source

    The operation is performed in place without gradient tracking.

    Args:
        target: Target neural network.
        source: Source neural network.
        tau: Soft-update coefficient.

    Returns:
        None.
    """

    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be between 0 and 1.")

    # Target networks are updated without gradient tracking.
    with torch.no_grad():

        for target_param, source_param in zip(
            target.parameters(),
            source.parameters(),
        ):
            target_param.mul_(1.0 - tau)
            target_param.add_(
                source_param,
                alpha=tau,
            )


def td3_update(
    agent,
    batch,
    step,
    gamma=0.5,
    tau=0.005,
    policy_noise=0.2,
    noise_clip=0.5,
    policy_delay=2,
    smooth_weight=1.0,
    a_max=4.0,
    generator=None,
    update_actor=True,
):
    """
    Perform one TD3 optimization update.

    The two critic networks are updated on every call. The actor
    and all target networks are updated only when the delayed
    policy-update condition is satisfied.

    Target action smoothing is used to improve critic training.

    The actor objective combines Q-value maximization with the
    driving smoothness penalty.

    Args:
        agent: Dictionary containing:
            actor:       Online action network.
            actor_targ:  Target action network.
            q1:          First online critic.
            q2:          Second online critic.
            q1_targ:     First target critic.
            q2_targ:     Second target critic.
            actor_opt:   Actor optimizer.
            critic_opt:  Joint critic optimizer.

        batch: Dictionary containing:
            feat:        Current features, (B, d).
            action:      Recorded actions, (B, 2).
            reward:      Rewards, (B,).
            next_feat:   Next-state features, (B, d).
            done:        Episode termination flags, (B,).
            prev_action: Previous actions, (B, 2).
            speed:       Vehicle speeds, (B,).

        step: Current update step.
        gamma: Discount factor.
        tau: Target-network soft-update coefficient.
        policy_noise: Standard deviation of target policy noise.
        noise_clip: Maximum magnitude of target policy noise.
        policy_delay: Number of critic updates between actor updates.
        smooth_weight: Weight of the smoothness penalty.
        a_max: Maximum target-action magnitude.
        generator: Optional PyTorch random generator.
        update_actor: Whether actor updates are enabled.

    Returns:
        Dictionary containing:
            critic: Python float containing the critic loss.
            actor: Python float containing the actor loss,
                   or None when the actor is not updated.
    """

    # ---------------------------------------------------------
    # 1. Validate configuration.
    # ---------------------------------------------------------

    if step < 0:
        raise ValueError("step must be non-negative.")

    if gamma < 0:
        raise ValueError("gamma must be non-negative.")

    if policy_delay <= 0:
        raise ValueError("policy_delay must be positive.")

    if policy_noise < 0 or noise_clip < 0:
        raise ValueError("Noise parameters must be non-negative.")

    if a_max <= 0:
        raise ValueError("a_max must be positive.")

    # ---------------------------------------------------------
    # 2. Retrieve training data.
    # ---------------------------------------------------------

    feat = batch["feat"]
    action = batch["action"]
    reward = batch["reward"]
    next_feat = batch["next_feat"]
    done = batch["done"]

    prev_action = batch["prev_action"]
    speed = batch["speed"]

    # ---------------------------------------------------------
    # 3. Calculate the target Q-value without gradients.
    # ---------------------------------------------------------

    with torch.no_grad():

        # Generate Gaussian target-policy smoothing noise.
        noise = (
            policy_noise
            * torch.randn(
                action.shape,
                generator=generator,
                device=action.device,
                dtype=action.dtype,
            )
        )

        # Clip the noise to the specified range.
        noise = noise.clamp(
            min=-noise_clip,
            max=noise_clip,
        )

        # Generate the target action using the target actor.
        target_action = agent["actor_targ"](
            next_feat
        )[:, :2]

        # Add clipped smoothing noise and constrain the action.
        target_action = (
            target_action + noise
        ).clamp(
            min=-a_max,
            max=a_max,
        )

        # Evaluate the next state-action pair using both target critics.
        target_q1 = agent["q1_targ"](
            next_feat,
            target_action,
        )

        target_q2 = agent["q2_targ"](
            next_feat,
            target_action,
        )

        # Use the smaller Q-value to reduce overestimation.
        target_q = torch.minimum(
            target_q1,
            target_q2,
        )

        # Bellman target:
        #
        # y = reward + gamma * (1 - done) * min(Q1', Q2')
        y = (
            reward
            + gamma
            * (1.0 - done.to(dtype=reward.dtype))
            * target_q
        )

    # ---------------------------------------------------------
    # 4. Update both online critics.
    # ---------------------------------------------------------

    # Evaluate both critics using the recorded action.
    current_q1 = agent["q1"](
        feat,
        action,
    )

    current_q2 = agent["q2"](
        feat,
        action,
    )

    # Combined critic mean squared error.
    critic_loss = (
        F.mse_loss(current_q1, y)
        + F.mse_loss(current_q2, y)
    )

    # Clear gradients for both critics.
    agent["critic_opt"].zero_grad(
        set_to_none=True
    )

    # Backpropagate the combined critic loss.
    critic_loss.backward()

    # Update both critics using the joint optimizer.
    agent["critic_opt"].step()

    # ---------------------------------------------------------
    # 5. Update the actor periodically.
    # ---------------------------------------------------------

    actor_loss_value = None

    if update_actor and step % policy_delay == 0:

        # Freeze critic parameters during the actor update.
        # Gradients must still flow through the critic's action
        # input so that the actor can receive policy gradients.
        critic_parameters = (
            list(agent["q1"].parameters())
            + list(agent["q2"].parameters())
        )

        previous_requires_grad = [
            parameter.requires_grad
            for parameter in critic_parameters
        ]

        try:
            for parameter in critic_parameters:
                parameter.requires_grad_(False)

            # -------------------------------------------------
            # 5a. Generate the current actor's actions.
            # -------------------------------------------------

            actor_action = agent["actor"](
                feat
            )[:, :2]

            # -------------------------------------------------
            # 5b. Maximize the first critic's Q-value.
            # -------------------------------------------------

            q_actor = agent["q1"](
                feat,
                actor_action,
            )

            policy_loss = -q_actor.mean()

            # -------------------------------------------------
            # 5c. Calculate the driving smoothness penalty.
            # -------------------------------------------------

            smooth_loss = smoothness_cost(
                actor_action[:, 0],
                actor_action[:, 1],
                prev_action[:, 0],
                prev_action[:, 1],
                speed,
            ).mean()

            # Total actor objective.
            actor_loss = (
                policy_loss
                + smooth_weight * smooth_loss
            )

            # -------------------------------------------------
            # 5d. Update actor parameters.
            # -------------------------------------------------

            agent["actor_opt"].zero_grad(
                set_to_none=True
            )

            actor_loss.backward()

            agent["actor_opt"].step()

            actor_loss_value = float(
                actor_loss.detach().item()
            )

        finally:
            # Restore critic gradient settings.
            for parameter, requires_grad in zip(
                critic_parameters,
                previous_requires_grad,
            ):
                parameter.requires_grad_(requires_grad)

        # -----------------------------------------------------
        # 5e. Soft-update all target networks.
        # -----------------------------------------------------

        soft_update(
            agent["actor_targ"],
            agent["actor"],
            tau,
        )

        soft_update(
            agent["q1_targ"],
            agent["q1"],
            tau,
        )

        soft_update(
            agent["q2_targ"],
            agent["q2"],
            tau,
        )

    # ---------------------------------------------------------
    # 6. Return scalar training metrics.
    # ---------------------------------------------------------

    return {
        "critic": float(critic_loss.detach().item()),
        "actor": actor_loss_value,
    }

# Step 13 - post_train
def post_train(
    policy,
    roads,
    rounds,
    updates=1000,
    batch_size=256,
    steps=150,
    action_noise=0.3,
    actor_lr=0.0001,
    critic_lr=0.001,
    critic_warmup=500,
    gamma=0.5,
    generator=None,
):
    """
    Post-train a pre-trained driving policy using TD3.

    Only the action head of the driving policy is updated.
    All other policy parameters remain frozen.

    Each round:
        1. Collect closed-loop driving rollouts.
        2. Calculate rewards using delayed expert forecasts.
        3. Construct state-action-reward transitions.
        4. Append transitions to the replay buffer.
        5. Perform TD3 updates using randomly sampled minibatches.

    Args:
        policy: Pre-trained DrivingPolicy.
        roads: Simulator road configuration.
        rounds: Number of data-collection rounds.
        updates: Number of TD3 updates per round.
        batch_size: Number of transitions per minibatch.
        steps: Number of closed-loop driving steps.
        action_noise: Gaussian exploration noise during driving.
        actor_lr: Learning rate for the action head.
        critic_lr: Learning rate for both critics.
        critic_warmup: Number of initial critic-only updates.
        gamma: Discount factor.
        generator: Optional PyTorch random generator.

    Returns:
        Dictionary containing:
            history: Mean reward for each driving round.
            agent: Dictionary of TD3 networks and optimizers.
            buffer: Replay buffer containing collected transitions.
    """

    # ---------------------------------------------------------
    # 1. Validate training configuration.
    # ---------------------------------------------------------

    if rounds < 0 or updates < 0:
        raise ValueError("rounds and updates must be non-negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if steps <= 3:
        raise ValueError("steps must be greater than 3.")

    if critic_warmup < 0:
        raise ValueError("critic_warmup must be non-negative.")

    if actor_lr <= 0 or critic_lr <= 0:
        raise ValueError("Learning rates must be positive.")

    # ---------------------------------------------------------
    # 2. Freeze the complete driving policy.
    # ---------------------------------------------------------

    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    # Unfreeze only the action prediction head.
    for parameter in policy.action_head.parameters():
        parameter.requires_grad_(True)

    # ---------------------------------------------------------
    # 3. Initialize the TD3 agent.
    # ---------------------------------------------------------

    # The existing action head acts as the online actor.
    actor = policy.action_head

    # Create a target copy of the actor.
    actor_targ = copy.deepcopy(actor)

    # Initialize the two online critics.
    q1 = Critic(policy.dim)
    q2 = Critic(policy.dim)

    # Create their corresponding target networks.
    q1_targ = copy.deepcopy(q1)
    q2_targ = copy.deepcopy(q2)

    # Match the critics to the policy's device and dtype.
    policy_parameter = next(policy.parameters())

    q1 = q1.to(
        device=policy_parameter.device,
        dtype=policy_parameter.dtype,
    )

    q2 = q2.to(
        device=policy_parameter.device,
        dtype=policy_parameter.dtype,
    )

    q1_targ = q1_targ.to(
        device=policy_parameter.device,
        dtype=policy_parameter.dtype,
    )

    q2_targ = q2_targ.to(
        device=policy_parameter.device,
        dtype=policy_parameter.dtype,
    )

    # Keep all target-network parameters frozen.
    for target_network in (
        actor_targ,
        q1_targ,
        q2_targ,
    ):
        for parameter in target_network.parameters():
            parameter.requires_grad_(False)

    # ---------------------------------------------------------
    # 4. Create optimizers.
    # ---------------------------------------------------------

    actor_opt = torch.optim.Adam(
        actor.parameters(),
        lr=actor_lr,
    )

    # One optimizer jointly updates both critics.
    critic_opt = torch.optim.Adam(
        list(q1.parameters()) + list(q2.parameters()),
        lr=critic_lr,
    )

    # Assemble the agent dictionary.
    agent = {
        "actor": actor,
        "actor_targ": actor_targ,
        "q1": q1,
        "q2": q2,
        "q1_targ": q1_targ,
        "q2_targ": q2_targ,
        "actor_opt": actor_opt,
        "critic_opt": critic_opt,
    }

    # ---------------------------------------------------------
    # 5. Initialize the replay buffer and training history.
    # ---------------------------------------------------------

    # Each buffer entry stores flattened transitions.
    buffer = {}

    history = []

    # Update counter shared across all rounds.
    update_count = 0

    # ---------------------------------------------------------
    # 6. Collect experiences over multiple driving rounds.
    # ---------------------------------------------------------

    for round_idx in range(rounds):

        # -----------------------------------------------------
        # 6a. Run a closed-loop simulation.
        # -----------------------------------------------------

        log = drive(
            policy,
            roads,
            steps=steps,
            action_noise=action_noise,
            generator=generator,
            record=True,
        )

        # -----------------------------------------------------
        # 6b. Calculate delayed-forecast rewards.
        # -----------------------------------------------------

        rewards = reward_terms(
            log["acc_lat"],
            log["acc_long"],
            log["fc_lat"],
            log["fc_long"],
        )

        # -----------------------------------------------------
        # 6c. Reconstruct actions including exploration noise.
        # -----------------------------------------------------

        # The action stored in the replay buffer must match
        # the action that was actually applied to the simulator.
        actions = torch.stack(
            [
                log["cmd_lat"],
                log["cmd_long"],
            ],
            dim=-1,
        )

        # -----------------------------------------------------
        # 6d. Construct transitions.
        # -----------------------------------------------------

        # Rewards are unavailable for the first three steps.
        #
        # Therefore, transitions are collected from:
        # t = 3, 4, ..., steps - 1.
        #
        # Current state:
        #     feat[:, t]
        #
        # Current action:
        #     actions[:, t]
        #
        # Reward:
        #     rewards[:, t]
        #
        # Next state:
        #     feat[:, t + 1]

        transitions = {
            "feat": log["feat"][:, 3:steps],
            "action": actions[:, 3:steps],
            "reward": rewards[:, 3:steps],
            "next_feat": log["feat"][:, 4:steps + 1],
            "done": log["reset"][:, 3:steps],
            "prev_action": actions[:, 2:steps - 1],
            "speed": log["speed"][:, 3:steps],
        }

        # -----------------------------------------------------
        # 6e. Flatten road and temporal dimensions.
        # -----------------------------------------------------

        # Original shape:
        #     (n, steps - 3, ...)
        #
        # Flattened shape:
        #     (n * (steps - 3), ...)

        flat_transitions = {
            key: value.reshape(
                -1,
                *value.shape[2:],
            ).detach()
            for key, value in transitions.items()
        }

        # -----------------------------------------------------
        # 6f. Append the new transitions to the replay buffer.
        # -----------------------------------------------------

        if not buffer:
            buffer = flat_transitions
        else:
            for key in buffer:
                buffer[key] = torch.cat(
                    [
                        buffer[key],
                        flat_transitions[key],
                    ],
                    dim=0,
                )

        # -----------------------------------------------------
        # 6g. Store the mean reward for this round.
        # -----------------------------------------------------

        round_reward = rewards[:, 3:].mean()

        history.append(
            float(round_reward.detach().item())
        )

        # -----------------------------------------------------
        # 7. Perform TD3 updates using replay-buffer samples.
        # -----------------------------------------------------

        buffer_size = buffer["feat"].shape[0]

        for _ in range(updates):

            # -------------------------------------------------
            # 7a. Sample random transition indices.
            # -------------------------------------------------

            idx = torch.randint(
                0,
                buffer_size,
                (batch_size,),
                generator=generator,
            ).to(buffer["feat"].device)

            # -------------------------------------------------
            # 7b. Construct a minibatch.
            # -------------------------------------------------

            minibatch = {
                key: value[idx]
                for key, value in buffer.items()
            }

            # -------------------------------------------------
            # 7c. Perform one TD3 update.
            # -------------------------------------------------

            td3_update(
                agent,
                minibatch,
                step=update_count,
                gamma=gamma,
                generator=generator,
                update_actor=(
                    update_count >= critic_warmup
                ),
            )

            # The counter continues across all rounds.
            update_count += 1

    # ---------------------------------------------------------
    # 8. Return training results.
    # ---------------------------------------------------------

    return {
        "history": history,
        "agent": agent,
        "buffer": buffer,
    }

# Step 14 - distill
def distill(
    student,
    teacher,
    data,
    steps,
    batch_size=32,
    lr=0.001,
    gt_weight=1.0,
    anchor_weight=0.0,
    lookahead=(0.1, 1.0),
    generator=None,
):
    """
    Train a student driving policy to match a teacher's predictions.

    The training objective combines:

        1. Knowledge distillation loss (L_KD).
        2. Optional ground-truth supervision loss (L_GT).
        3. Optional weight anchoring penalty.

    The total objective is:

        L = L_KD
            + gt_weight * L_GT
            + anchor_weight * ||W - W0||^2

    The teacher is evaluated without gradient tracking.
    The student is trained in place.

    Args:
        student: Smaller DrivingPolicy model to train.
        teacher: Larger, trained DrivingPolicy model.
        data: Recorded training drives or cached simulation windows.
        steps: Number of optimization iterations.
        batch_size: Number of sampled training windows.
        lr: AdamW learning rate.
        gt_weight: Weight applied to ground-truth supervision.
        anchor_weight: Weight applied to the parameter anchoring penalty.
        lookahead: Minimum and maximum random lookahead times.
        generator: Optional PyTorch random number generator.

    Returns:
        List of scalar training losses as Python floats.
    """

    # ---------------------------------------------------------
    # 1. Validate training configuration.
    # ---------------------------------------------------------

    if steps < 0:
        raise ValueError("steps must be non-negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if lr <= 0:
        raise ValueError("lr must be positive.")

    if gt_weight < 0 or anchor_weight < 0:
        raise ValueError("Loss weights must be non-negative.")

    if len(lookahead) != 2:
        raise ValueError("lookahead must contain (lo, hi).")

    lo, hi = lookahead

    if lo <= 0 or hi < lo:
        raise ValueError(
            "Lookahead bounds must satisfy 0 < lo <= hi."
        )

    if gt_weight != 0 and "plan" not in data:
        raise ValueError(
            "Ground-truth training requires plan labels."
        )

    # ---------------------------------------------------------
    # 2. Preserve the original student parameters.
    # ---------------------------------------------------------

    # Create detached copies of every student parameter.
    # These serve as the reference weights W0 for the
    # optional anchoring regularization.
    initial_weights = [
        parameter.detach().clone()
        for parameter in student.parameters()
    ]

    # ---------------------------------------------------------
    # 3. Initialize optimizer and model modes.
    # ---------------------------------------------------------

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=lr,
        weight_decay=0.0,
    )

    student.train()
    teacher.eval()

    losses = []

    # ---------------------------------------------------------
    # 4. Knowledge distillation training loop.
    # ---------------------------------------------------------

    for step in range(steps):

        # -----------------------------------------------------
        # 4a. Sample training windows.
        # -----------------------------------------------------

        n_idx, k_idx = sample_windows(
            data,
            batch_size,
            student.n_frames,
            generator=generator,
        )

        batch = window_batch(
            data,
            n_idx,
            k_idx,
            student.n_frames,
        )

        # -----------------------------------------------------
        # 4b. Select steering and acceleration lookahead times.
        # -----------------------------------------------------

        if "lookahead" in batch:

            # Use pre-recorded lookahead times when available.
            look = batch["lookahead"]

        else:

            # Otherwise, sample independent random lookahead
            # times for steering and acceleration.
            random_values = torch.rand(
                batch_size,
                2,
                generator=generator,
            )

            random_values = random_values.to(
                device=batch["frames"].device,
                dtype=batch["frames"].dtype,
            )

            look = lo + (hi - lo) * random_values

        # Ensure consistent device and dtype.
        look = look.to(
            device=batch["frames"].device,
            dtype=batch["frames"].dtype,
        )

        # -----------------------------------------------------
        # 4c. Generate teacher predictions without gradients.
        # -----------------------------------------------------

        with torch.no_grad():

            teacher_out = teacher(
                batch["frames"],
                look,
                batch["speed"],
            )

            # Construct soft targets from teacher predictions.
            #
            # The sigmoid converts teacher lane logits into
            # soft lane-presence probabilities.
            B, T = batch["speed"].shape

            soft = {
                "plan": teacher_out["plan_mu"],
                "lane": teacher_out["lane_mu"],
                "lane_present": torch.sigmoid(
                    teacher_out["lane_logit"]
                ),
                "has_lane": torch.ones(
                    B,
                    T,
                    device=batch["frames"].device,
                    dtype=batch["frames"].dtype,
                ),
                "action": teacher_out["action_mu"],
            }

        # -----------------------------------------------------
        # 4d. Generate student predictions.
        # -----------------------------------------------------

        student_out = student(
            batch["frames"],
            look,
            batch["speed"],
        )

        # -----------------------------------------------------
        # 4e. Calculate knowledge distillation loss.
        # -----------------------------------------------------

        # The student learns to match:
        #   - Teacher plan predictions.
        #   - Teacher lane geometry.
        #   - Teacher lane-presence probabilities.
        #   - Teacher action predictions.
        #
        # Reconstruction is excluded from the KD objective.

        kd_loss, _ = pretrain_loss(
            student_out,
            soft,
            weights={"unvision": 0.0},
        )

        total_loss = kd_loss

        # -----------------------------------------------------
        # 4f. Optionally calculate ground-truth supervision.
        # -----------------------------------------------------

        if gt_weight != 0:

            # Generate action labels from the ground-truth plans.
            batch["action"] = actions_for(
                batch["plan"],
                look,
            )

            gt_loss, _ = pretrain_loss(
                student_out,
                batch,
            )

            total_loss = (
                total_loss
                + gt_weight * gt_loss
            )

        # -----------------------------------------------------
        # 4g. Optionally calculate weight anchoring penalty.
        # -----------------------------------------------------

        if anchor_weight != 0:

            # Penalize the squared distance between current
            # student weights and their original values W0.
            #
            # All student parameters are included.

            anchor_loss = sum(
                (
                    parameter - initial_parameter
                ).square().sum()
                for parameter, initial_parameter in zip(
                    student.parameters(),
                    initial_weights,
                )
            )

            total_loss = (
                total_loss
                + anchor_weight * anchor_loss
            )

        # -----------------------------------------------------
        # 4h. Backpropagation and optimization.
        # -----------------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        total_loss.backward()

        # Clip the global gradient norm for stable optimization.
        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        # Record the complete training objective as a Python float.
        losses.append(
            float(total_loss.detach().item())
        )

    return losses


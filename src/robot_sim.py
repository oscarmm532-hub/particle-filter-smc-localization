import numpy as np


def simulate_beacon_navigation(
    n_steps: int = 75,
    motion_noise_true: float = 0.12,
    sensor_noise_true: float = 0.55,
    kidnap_event: bool = False,
    seed: int = 42,
) -> dict:
  """Simula un robot 2D moviéndose entre balizas con mediciones range-only."""
  rng = np.random.default_rng(seed)
  bounds = (0.0, 20.0, 0.0, 20.0)
  beacons = np.array([
      [2.5, 2.5],
      [17.5, 3.0],
      [17.0, 17.5],
      [3.0, 16.5],
  ], dtype=float)

  true_pos = np.zeros((n_steps, 2), dtype=float)
  controls = np.zeros((n_steps, 2), dtype=float)
  measurements = np.zeros((n_steps, len(beacons)), dtype=float)

  # Trayectoria curva suave dentro de [2, 18] x [2, 18]
  t_vals = np.linspace(0.0, 2.0 * np.pi, n_steps)
  planned = np.column_stack([
      10.0 + 5.8 * np.cos(t_vals),
      10.0 + 5.2 * np.sin(t_vals) + 1.2 * np.sin(2.0 * t_vals),
  ])

  pos = planned[0].copy()
  kidnap_step = n_steps // 2 if kidnap_event else -1

  for t in range(n_steps):
    if t == 0:
      u = np.array([0.0, 0.0], dtype=float)
    else:
      u = planned[t] - planned[t - 1]
    controls[t] = u

    pos = pos + u + rng.normal(0.0, motion_noise_true, size=2)
    if t == kidnap_step:
      # Salto abrupto de "kidnapped robot" para evaluar recuperación multimodal
      pos = np.array([4.5, 14.5], dtype=float)

    pos[0] = np.clip(pos[0], bounds[0] + 0.5, bounds[1] - 0.5)
    pos[1] = np.clip(pos[1], bounds[2] + 0.5, bounds[3] - 0.5)
    true_pos[t] = pos

    dists = np.linalg.norm(beacons - pos[None, :], axis=1)
    measurements[t] = np.maximum(dists + rng.normal(0.0, sensor_noise_true, size=len(beacons)), 0.05)

  return {
      "true_pos": true_pos,
      "controls": controls,
      "measurements": measurements,
      "beacons": beacons,
      "bounds": bounds,
      "kidnap_step": kidnap_step,
  }


def compute_localization_errors(true_pos: np.ndarray, est_pos: np.ndarray) -> dict:
  """Calcula error euclidiano por paso y RMSE global."""
  err = np.linalg.norm(true_pos - est_pos, axis=1)
  return {
      "err": err,
      "rmse": float(np.sqrt(np.mean(err**2))),
      "final_err": float(err[-1]),
  }

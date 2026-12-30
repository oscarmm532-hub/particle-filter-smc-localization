import time
import numpy as np


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Remuestreo sistemático O(N) de baja varianza."""
  n = len(weights)
  positions = (rng.uniform(0.0, 1.0) + np.arange(n)) / n
  cdf = np.cumsum(weights)
  cdf[-1] = 1.0
  indexes = np.searchsorted(cdf, positions)
  return np.clip(indexes, 0, n - 1)


def effective_sample_size(weights: np.ndarray) -> float:
  """Calcula el tamaño efectivo de muestra N_eff = 1 / sum(w_i^2)."""
  return float(1.0 / max(float(np.sum(weights**2)), 1e-12))


def run_particle_filter(
    controls: np.ndarray,
    measurements: np.ndarray,
    beacons: np.ndarray,
    bounds: tuple[float, float, float, float] = (0.0, 20.0, 0.0, 20.0),
    n_particles: int = 800,
    motion_noise: float = 0.25,
    sensor_noise: float = 0.65,
    resample_ratio: float = 0.50,
    roughening_std: float = 0.08,
    seed: int = 42,
) -> dict:
  """Ejecuta un Filtro de Partículas (Bootstrap SMC) para localización 2D range-only."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  xmin, xmax, ymin, ymax = bounds
  T = len(controls)

  # Inicialización uniforme global (permite localización sin pose inicial conocida)
  particles = np.column_stack([
      rng.uniform(xmin, xmax, size=n_particles),
      rng.uniform(ymin, ymax, size=n_particles),
  ])
  weights = np.full(n_particles, 1.0 / n_particles, dtype=float)

  est_means = np.zeros((T, 2), dtype=float)
  est_stds = np.zeros((T, 2), dtype=float)
  neff_hist = np.zeros(T, dtype=float)
  resampled_steps = []
  snapshots: dict[int, tuple[np.ndarray, np.ndarray]] = {}

  # Guardar fotogramas clave para visualización
  snap_steps = {0, T // 3, (2 * T) // 3, T - 1}

  for t in range(T):
    # 1. Predicción: propagar partículas con control de odometría + ruido
    u = controls[t]
    particles += u[None, :] + rng.normal(0.0, motion_noise, size=(n_particles, 2))
    particles[:, 0] = np.clip(particles[:, 0], xmin, xmax)
    particles[:, 1] = np.clip(particles[:, 1], ymin, ymax)

    # 2. Actualización: log-verosimilitud gaussiana sobre distancias a balizas
    z_t = measurements[t]  # shape: (n_beacons,)
    diffs = particles[:, None, :] - beacons[None, :, :]  # (N, B, 2)
    dists = np.sqrt(np.sum(diffs**2, axis=2))  # (N, B)
    residuals = dists - z_t[None, :]
    log_lik = -0.5 * np.sum((residuals / max(sensor_noise, 1e-4)) ** 2, axis=1)

    log_w = np.log(np.maximum(weights, 1e-300)) + log_lik
    log_w -= np.max(log_w)  # estabilidad numérica
    weights = np.exp(log_w)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12 or not np.isfinite(w_sum):
      weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
    else:
      weights /= w_sum

    # 3. Estimación ponderada (media y desviación estándar)
    mean_t = np.sum(weights[:, None] * particles, axis=0)
    var_t = np.sum(weights[:, None] * ((particles - mean_t[None, :]) ** 2), axis=0)
    est_means[t] = mean_t
    est_stds[t] = np.sqrt(np.maximum(var_t, 1e-8))

    neff = effective_sample_size(weights)
    neff_hist[t] = neff

    if t in snap_steps:
      snapshots[t] = (particles.copy(), weights.copy())

    # 4. Remuestreo sistemático adaptativo cuando N_eff < umbral * N
    if neff < resample_ratio * n_particles:
      idx = systematic_resample(weights, rng)
      particles = particles[idx]
      # Pequeño roughening para evitar colapso total de diversidad
      if roughening_std > 0.0:
        particles += rng.normal(0.0, roughening_std, size=particles.shape)
        particles[:, 0] = np.clip(particles[:, 0], xmin, xmax)
        particles[:, 1] = np.clip(particles[:, 1], ymin, ymax)
      weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
      resampled_steps.append(t)

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "est_means": est_means,
      "est_stds": est_stds,
      "neff": neff_hist,
      "resampled_steps": resampled_steps,
      "final_particles": particles,
      "final_weights": weights,
      "snapshots": snapshots,
      "runtime_ms": float(elapsed_ms),
  }

import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from particle_filter import run_particle_filter
from robot_sim import compute_localization_errors, simulate_beacon_navigation

st.set_page_config(
    page_title="Particle Filter (SMC) Localization Lab",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Particle Filter (SMC): 2D Range-Only Robot Localization")
st.markdown(
    "From-scratch **Sequential Monte Carlo (Bootstrap) Particle Filter** built with **Python**,"
    " **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, featuring **adaptive systematic"
    " resampling**, **$N_{\\text{eff}}$ degeneracy monitoring**, and **global initialization**."
)

with st.sidebar:
  st.header("Particle Filter Controls")
  n_particles = st.slider("Number of Particles (N)", 150, 2000, 800, 50)
  n_steps = st.slider("Trajectory Steps (T)", 40, 110, 75, 5)
  motion_noise = st.slider("Odometry Noise σ_u", 0.05, 0.80, 0.25, 0.05)
  sensor_noise = st.slider("Beacon Range Noise σ_z", 0.20, 2.00, 0.65, 0.05)
  resample_ratio = st.slider("Resample Threshold (N_eff / N)", 0.20, 0.90, 0.50, 0.05)
  kidnap_event = st.checkbox("Trigger Kidnapped Robot Event", value=False)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

sim = simulate_beacon_navigation(
    n_steps=n_steps,
    motion_noise_true=max(motion_noise * 0.5, 0.05),
    sensor_noise_true=max(sensor_noise * 0.85, 0.15),
    kidnap_event=kidnap_event,
    seed=int(seed),
)

pf = run_particle_filter(
    controls=sim["controls"],
    measurements=sim["measurements"],
    beacons=sim["beacons"],
    bounds=sim["bounds"],
    n_particles=n_particles,
    motion_noise=motion_noise,
    sensor_noise=sensor_noise,
    resample_ratio=resample_ratio,
    roughening_std=0.14 if kidnap_event else 0.06,
    seed=int(seed) + 11,
)

metrics = compute_localization_errors(sim["true_pos"], pf["est_means"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Position RMSE", f"{metrics['rmse']:.2f} m", delta=f"Final: {metrics['final_err']:.2f} m")
m2.metric("Mean Effective N_eff", f"{np.mean(pf['neff']):.0f} / {n_particles}")
m3.metric("Resampling Events", f"{len(pf['resampled_steps'])}")
m4.metric("Filter Runtime", f"{pf['runtime_ms']:.2f} ms")

col_map, col_diag = st.columns([1.22, 1.0])

with col_map:
  st.subheader("1. 2D Arena, Beacons & Particle Cloud")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.9), dpi=120)
  xmin, xmax, ymin, ymax = sim["bounds"]

  # Nube final de partículas
  pts = pf["final_particles"]
  ax1.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.28, color="#3b82f6", label="Final Particles")

  # Balizas fijas
  ax1.scatter(
      sim["beacons"][:, 0],
      sim["beacons"][:, 1],
      marker="^",
      s=120,
      color="#f59e0b",
      edgecolor="#111827",
      linewidth=0.8,
      zorder=5,
      label="Range Beacons",
  )

  # Trayectoria real y estimada
  ax1.plot(sim["true_pos"][:, 0], sim["true_pos"][:, 1], color="#111827", linewidth=2.3, label="True Path")
  ax1.plot(pf["est_means"][:, 0], pf["est_means"][:, 1], color="#dc2626", linestyle="--", linewidth=1.9, label="SMC Estimate")
  ax1.scatter([sim["true_pos"][-1, 0]], [sim["true_pos"][-1, 1]], color="#10b981", s=85, zorder=6, label="Final True Pose")

  ax1.set_xlim(xmin, xmax)
  ax1.set_ylim(ymin, ymax)
  ax1.set_xlabel("X Position (m)")
  ax1.set_ylabel("Y Position (m)")
  ax1.set_title("Global Localization Without Known Starting Pose", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_diag:
  st.subheader("2. Localization Error & N_eff Degeneracy")
  fig2, (ax_err, ax_neff) = plt.subplots(2, 1, figsize=(5.8, 4.9), dpi=120, sharex=True)
  t_axis = np.arange(n_steps)

  ax_err.plot(t_axis, metrics["err"], color="#dc2626", linewidth=1.9, label=f"Error (RMSE={metrics['rmse']:.2f} m)")
  if sim["kidnap_step"] >= 0:
    ax_err.axvline(sim["kidnap_step"], color="#7c3aed", linestyle=":", linewidth=1.6, label="Kidnap Event")
  ax_err.set_ylabel("Euclidean Error (m)")
  ax_err.legend(fontsize=7.8, loc="upper right")
  ax_err.grid(True, linestyle="--", alpha=0.35)

  ax_neff.plot(t_axis, pf["neff"], color="#2563eb", linewidth=1.9, label="N_eff")
  thresh = resample_ratio * n_particles
  ax_neff.axhline(thresh, color="#f59e0b", linestyle="--", linewidth=1.4, label=f"Threshold ({thresh:.0f})")
  if pf["resampled_steps"]:
    rs_idx = np.array(pf["resampled_steps"], dtype=int)
    ax_neff.scatter(rs_idx, pf["neff"][rs_idx], color="#dc2626", s=18, zorder=5, label="Resampled")
  ax_neff.set_xlabel("Time Step t")
  ax_neff.set_ylabel("Effective Sample Size")
  ax_neff.legend(fontsize=7.4, loc="upper right", ncol=2)
  ax_neff.grid(True, linestyle="--", alpha=0.35)

  fig2.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.12, hspace=0.22)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Snapshot Summary Across Time")
snap_rows = []
for step, (p_snap, w_snap) in sorted(pf["snapshots"].items()):
  mean_s = np.sum(w_snap[:, None] * p_snap, axis=0)
  std_s = np.sqrt(np.sum(w_snap[:, None] * ((p_snap - mean_s[None, :]) ** 2), axis=0))
  snap_rows.append({
      "Step t": step,
      "True (x, y)": f"({sim['true_pos'][step, 0]:.2f}, {sim['true_pos'][step, 1]:.2f})",
      "Est (x, y)": f"({mean_s[0]:.2f}, {mean_s[1]:.2f})",
      "Spread σ_xy (m)": round(float(np.linalg.norm(std_s)), 3),
      "Error (m)": round(float(metrics["err"][step]), 3),
      "N_eff": round(float(pf["neff"][step]), 1),
  })
st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

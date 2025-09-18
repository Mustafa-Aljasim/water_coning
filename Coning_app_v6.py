import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Water Coning Prediction App", layout="wide")
st.title("💧 Water Coning Prediction Tool")

# ----------------------------
# Functions for correlations
# ----------------------------
def sobocinski_cornelius(phi, kh, kv, h, mu_o, mu_w, Bo, hp, krw, kro, qo, rho_o, rho_w):
    delta_rho = rho_w - rho_o
    dist = h - hp
    qc = 0.141e-4 * (delta_rho * kh * h * dist) / (mu_o * Bo)
    Z = 0.492e-4 * (delta_rho * kh * h * dist) / (mu_o * Bo * qo)
    
    tD_bt = None
    denominator_sc = 7.2 - 3 * Z
    if denominator_sc > 0:
        tD_bt = (4.1 + 1.752 * Z - 0.752 * Z**2) / denominator_sc

    M = (kro / krw) * (mu_w / mu_o)
    if M <= 1:
        alpha = 0.5
    elif M > 1 and M <= 10:
        alpha = 0.6
    else: # M > 10
        alpha = 0.7
    
    tbt = None
    if tD_bt is not None and tD_bt > 0:
        tbt = (20325 * mu_o * h * phi * tD_bt) / (delta_rho * kv * (1 + M**alpha))
    return qc, tbt, Z, M, tD_bt, alpha

def bournazel_jeanson(phi, kh, kv, h, hp, rho_o, rho_w, mu_o, Bo, krw, kro, qo, mu_w):
    delta_rho = rho_w - rho_o
    dist = h - hp
    qc = 0.1148e-4 * (delta_rho * kh * h * dist) / (mu_o * Bo)
    Z = 0.492e-4 * (delta_rho * kh * h * dist) / (mu_o * Bo * qo)
    
    tD_bt = None
    denominator_bj = 3 - 0.7 * Z
    if denominator_bj > 0:
        tD_bt = Z / denominator_bj
    
    # M and alpha are the same as in Sobocinski
    qc_sc, tbt_sc, _, M, _, alpha = sobocinski_cornelius(phi, kh, kv, h, mu_o, mu_w, Bo, hp, krw, kro, qo, rho_o, rho_w)

    tbt = None
    if tD_bt is not None and tD_bt > 0:
        tbt = (20325 * mu_o * h * phi * tD_bt) / (delta_rho * kv * (1 + M**alpha))
    return qc, tbt, Z, M, tD_bt, alpha

# ----------------------------
# Sidebar - Select Mode
# ----------------------------
st.sidebar.header("Input Parameters")
# ----------------------------
# Deterministic Mode
# ----------------------------

st.header("📌 Deterministic Point Calculation")

    # User inputs
phi = st.sidebar.number_input("Porosity (fraction)", 0.01, 0.5, 0.25, 0.01)
kh = st.sidebar.number_input("Horizontal Permeability (mD)", 1.0, 5000.0, 100.0, 10.0)
kv = st.sidebar.number_input("Vertical Permeability (mD)", 0.1, 1000.0, 20.0, 1.0)
h = st.sidebar.number_input("Oil Column thickness (ft)", 10.0, 500.0, 100.0, 5.0)
hp = st.sidebar.number_input("Perforated Interval (ft)", 0.0, 100.0, 20.0, 1.0)
mu_o = st.sidebar.number_input("Oil viscosity (cp)", 0.1, 10.0, 1.0, 0.1)
mu_w = st.sidebar.number_input("Water viscosity (cp)", 0.1, 10.0, 0.5, 0.1)
rho_o = st.sidebar.number_input("Oil density (lb/ft³)", 20.0, 100.0, 50.0, 1.0)
rho_w = st.sidebar.number_input("Water density (lb/ft³)", 50.0, 100.0, 62.4, 1.0)   
Bo = st.sidebar.number_input("Oil FVF (rb/stb)", 1.0, 2.0, 1.2, 0.01)
kro = st.sidebar.number_input("kro (at Swc)", 0.0, 1.0, 0.8, 0.01)
krw = st.sidebar.number_input("krw (at Swc)", 0.0, 1.0, 0.2, 0.01)
qo = st.sidebar.number_input("Assumed Oil Rate Qo (STB/D)", 100.0, 10000.0, 1000.0, 100.0)

qc_sc, tbt_sc, Z_sc, M_sc, tD_bt_sc, alpha_sc = sobocinski_cornelius(phi, kh, kv, h, mu_o, mu_w, Bo, hp, krw, kro, qo, rho_o, rho_w)
qc_bj, tbt_bj, Z_bj, M_bj, tD_bt_bj, alpha_bj = bournazel_jeanson(phi, kh, kv, h, hp, rho_o, rho_w, mu_o, Bo, krw, kro, qo, mu_w)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Sobocinski–Cornelius")
    st.metric("Critical Rate Qc (STB/D)", f"{qc_sc:,.2f}")
    st.metric("Breakthrough Time tBT (days)", f"{tbt_sc:,.2f}" if tbt_sc is not None else "Invalid")
    st.markdown("---")
    st.write(f"**Intermediate Values:**")
    st.write(f"- Dimensionless Cone Height (Z): `{Z_sc:.3f}`")
    st.write(f"- Mobility Ratio (M): `{M_sc:.3f}`") # M is the same for both methods
    st.write(f"- Dimensionless Breakthrough Time (tD_bt): `{f'{tD_bt_sc:.3f}' if tD_bt_sc is not None else 'Invalid'}`")
    st.write(f"- Alpha (α): `{alpha_sc}`")

with col2:
    st.subheader("Bournazel–Jeanson")
    st.metric("Critical Rate Qc (STB/D)", f"{qc_bj:,.2f}")
    st.metric("Breakthrough Time tBT (days)", f"{tbt_bj:,.2f}" if tbt_bj is not None else "Invalid")
    st.markdown("---")
    st.write(f"**Intermediate Values:**")
    st.write(f"- Dimensionless Cone Height (Z): `{Z_bj:.3f}`")
    st.write(f"- Mobility Ratio (M): `{M_bj:.3f}`") # M is the same for both methods
    st.write(f"- Dimensionless Breakthrough Time (tD_bt): `{f'{tD_bt_bj:.3f}' if tD_bt_bj is not None else 'Invalid'}`")
    st.write(f"- Alpha (α): `{alpha_bj}`")

st.markdown("---")

# ----------------------------
# Sensitivity Analysis
# ----------------------------
st.header("🔬 Sensitivity Analysis")

# Select parameter to vary
sensitivity_param = st.selectbox(
    "Select parameter to vary:",
    ("Vertical Permeability (kv)", "Perforated Interval (hp)", "Horizontal Permeability (kh)", "Oil viscosity (mu_o)", "Porosity (phi)", "Relative Permeability to Oil (kro)", "Relative Permeability to Water (krw)"),
    key="sensitivity_param_selector"
)

# Define range based on selection
if sensitivity_param == "Vertical Permeability (kv)":
    param_range = st.slider(
        "Select range for kv (mD):",
        min_value=0.1, max_value=max(200.0, kv * 2), value=(max(0.1, kv/10), kv * 2), step=0.1
    )
    x_axis_label = "Vertical Permeability (kv, mD)"
    varied_param_key = 'kv'
elif sensitivity_param == "Perforated Interval (hp)":
    # Ensure the slider range is valid with respect to oil column thickness 'h'
    max_hp_slider = float(h - 1.0) if h > 1.0 else 0.0
    param_range = st.slider(
        "Select range for hp (ft):",
        min_value=0.0, max_value=max_hp_slider, value=(max(0.0, hp - 10), min(max_hp_slider, hp + 10)), step=1.0
    )
    x_axis_label = "Perforated Interval (hp, ft)"
    varied_param_key = 'hp'
elif sensitivity_param == "Horizontal Permeability (kh)":
    param_range = st.slider(
        "Select range for kh (mD):",
        min_value=1.0, max_value=max(1000.0, kh * 2), value=(max(1.0, kh / 5), kh * 2), step=1.0
    )
    x_axis_label = "Horizontal Permeability (kh, mD)"
    varied_param_key = 'kh'
elif sensitivity_param == "Oil viscosity (mu_o)":
    param_range = st.slider(
        "Select range for mu_o (cp):",
        min_value=0.1, max_value=max(5.0, mu_o * 2), value=(max(0.1, mu_o / 2), mu_o * 2), step=0.1
    )
    x_axis_label = "Oil viscosity (mu_o, cp)"
    varied_param_key = 'mu_o'
elif sensitivity_param == "Porosity (phi)":
    param_range = st.slider(
        "Select range for Porosity (fraction):",
        min_value=0.01, max_value=0.5, value=(max(0.01, phi - 0.05), min(0.5, phi + 0.05)), step=0.01
    )
    x_axis_label = "Porosity (phi, fraction)"
    varied_param_key = 'phi'
elif sensitivity_param == "Relative Permeability to Oil (kro)":
    param_range = st.slider(
        "Select range for kro (at Swc):",
        min_value=0.0, max_value=1.0, value=(max(0.0, kro - 0.2), min(1.0, kro + 0.2)), step=0.01
    )
    x_axis_label = "Relative Permeability to Oil (kro)"
    varied_param_key = 'kro'
elif sensitivity_param == "Relative Permeability to Water (krw)":
    param_range = st.slider(
        "Select range for krw (at Swc):",
        min_value=0.0, max_value=1.0, value=(max(0.0, krw - 0.2), min(1.0, krw + 0.2)), step=0.01
    )
    x_axis_label = "Relative Permeability to Water (krw)"
    varied_param_key = 'krw'

num_steps = st.number_input("Number of steps in sensitivity analysis", 10, 200, 50)

# Perform sensitivity calculations
param_values = np.linspace(param_range[0], param_range[1], num_steps)
results_tbt_sc, results_qc_sc = [], []
results_tbt_bj, results_qc_bj = [], []

for val in param_values:
    current_inputs = {'phi': phi, 'kh': kh, 'kv': kv, 'h': h, 'mu_o': mu_o, 'mu_w': mu_w, 'Bo': Bo, 'hp': hp, 'krw': krw, 'kro': kro, 'qo': qo, 'rho_o': rho_o, 'rho_w': rho_w}
    current_inputs[varied_param_key] = val

    qc_s, tbt_s, _, _, _, _ = sobocinski_cornelius(**current_inputs)
    qc_b, tbt_b, _, _, _, _ = bournazel_jeanson(**current_inputs)

    results_qc_sc.append(qc_s)
    results_tbt_sc.append(tbt_s)
    results_qc_bj.append(qc_b)
    results_tbt_bj.append(tbt_b)

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(param_values, results_tbt_sc, label="Sobocinski–Cornelius", color='blue')
ax1.plot(param_values, results_tbt_bj, label="Bournazel–Jeanson", color='red', linestyle='--')
ax1.set_xlabel(x_axis_label); ax1.set_ylabel("Breakthrough Time (days)"); ax1.set_title("tBT vs. " + sensitivity_param); ax1.legend(); ax1.grid(True)

ax2.plot(param_values, results_qc_sc, label="Sobocinski–Cornelius", color='blue')
ax2.plot(param_values, results_qc_bj, label="Bournazel–Jeanson", color='red', linestyle='--')
ax2.set_xlabel(x_axis_label); ax2.set_ylabel("Critical Rate (STB/D)"); ax2.set_title("Qc vs. " + sensitivity_param); ax2.legend(); ax2.grid(True)

fig.tight_layout()
st.pyplot(fig)

# ----------------------------

"""
app.py - Premium Streamlit UI
Near-Miss Accident Prediction System Using Data Mining Techniques
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import os
import time
import plotly.graph_objects as go
import plotly.express as px
from model import predict, train_and_evaluate, load_model, REPORT_PATH, DATA_PATH

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NearMiss AI · Smart Driving Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;800&display=swap');

/* ── Root variables ── */
:root {
  --bg:        #080d14;
  --panel:     #0d1520;
  --border:    #1b2d44;
  --accent:    #00d4ff;
  --accent2:   #00ff9d;
  --danger:    #ff2d5b;
  --warning:   #ffb800;
  --text:      #c8d8e8;
  --muted:     #4a6277;
  --glow-safe: 0 0 24px rgba(0,255,157,0.35);
  --glow-risk: 0 0 24px rgba(255,45,91,0.40);
  --glow-acc:  0 0 18px rgba(0,212,255,0.3);
}

/* ── App background ── */
.stApp { background: var(--bg); color: var(--text); font-family: 'Exo 2', sans-serif; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1280px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--panel);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Custom card ── */
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.4rem 1.6rem;
  margin-bottom: 1rem;
  position: relative;
  overflow: hidden;
}
.card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
}

/* ── Status badge ── */
.status-safe {
  background: rgba(0,255,157,0.08);
  border: 2px solid var(--accent2);
  border-radius: 16px;
  padding: 2rem;
  text-align: center;
  box-shadow: var(--glow-safe);
  animation: pulse-safe 2.5s infinite;
}
.status-risk {
  background: rgba(255,45,91,0.08);
  border: 2px solid var(--danger);
  border-radius: 16px;
  padding: 2rem;
  text-align: center;
  box-shadow: var(--glow-risk);
  animation: pulse-risk 1.5s infinite;
}
.status-idle {
  background: rgba(0,212,255,0.05);
  border: 2px dashed var(--border);
  border-radius: 16px;
  padding: 2rem;
  text-align: center;
}

@keyframes pulse-safe {
  0%,100% { box-shadow: 0 0 18px rgba(0,255,157,0.25); }
  50%      { box-shadow: 0 0 36px rgba(0,255,157,0.55); }
}
@keyframes pulse-risk {
  0%,100% { box-shadow: 0 0 18px rgba(255,45,91,0.30); }
  50%      { box-shadow: 0 0 40px rgba(255,45,91,0.65); }
}

/* ── Typography ── */
.title-main {
  font-family: 'Rajdhani', sans-serif;
  font-size: 2.8rem;
  font-weight: 700;
  letter-spacing: 2px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  margin: 0;
}
.subtitle {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.82rem;
  color: var(--muted);
  letter-spacing: 3px;
  text-transform: uppercase;
  margin-top: 4px;
}
.section-label {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 3px;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 0.4rem;
}
.big-status-text {
  font-family: 'Rajdhani', sans-serif;
  font-size: 3.5rem;
  font-weight: 700;
  letter-spacing: 4px;
  margin: 0.3rem 0;
}
.mono { font-family: 'Share Tech Mono', monospace; }

/* ── Metric chips ── */
.metric-chip {
  display: inline-block;
  background: rgba(0,212,255,0.06);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.55rem 1rem;
  margin: 0.25rem;
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.8rem;
  text-align: center;
}
.metric-val { font-size: 1.3rem; font-weight: 700; color: var(--accent); display: block; }

/* ── Model badge ── */
.model-badge {
  display: inline-block;
  background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(0,255,157,0.08));
  border: 1px solid var(--accent);
  border-radius: 20px;
  padding: 0.35rem 1rem;
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.78rem;
  color: var(--accent);
  letter-spacing: 1px;
}

/* ── Sliders / inputs ── */
.stSlider [data-testid="stThumb"] { background: var(--accent) !important; }
.stSlider [data-testid="stTrack"] { background: var(--border) !important; }

/* ── Button ── */
.stButton>button {
  width: 100%;
  background: linear-gradient(135deg, #005f80, #007a5a);
  color: #fff;
  border: none;
  border-radius: 10px;
  padding: 0.75rem 1.5rem;
  font-family: 'Rajdhani', sans-serif;
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: 2px;
  text-transform: uppercase;
  cursor: pointer;
  transition: all 0.25s ease;
  box-shadow: 0 4px 20px rgba(0,212,255,0.2);
}
.stButton>button:hover {
  background: linear-gradient(135deg, #0084b3, #00a87a);
  box-shadow: 0 4px 30px rgba(0,212,255,0.5);
  transform: translateY(-2px);
}

/* ── Risk bar ── */
.risk-bar-container {
  background: rgba(0,0,0,0.3);
  border: 1px solid var(--border);
  border-radius: 6px;
  height: 14px;
  overflow: hidden;
  margin: 0.5rem 0;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--panel); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

/* ── Table ── */
.dataframe th { background: var(--panel) !important; color: var(--accent) !important; }
.dataframe td { color: var(--text) !important; }

/* ── Number inputs ── */
input[type=number] { background: var(--panel) !important; color: var(--text) !important; border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def ensure_model():
    """Train if model doesn't exist, return report."""
    from dataset import generate_dataset
    if not os.path.exists(DATA_PATH):
        generate_dataset(output_path=DATA_PATH)
    if not os.path.exists("model.pkl"):
        train_and_evaluate()
    report = {}
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            report = json.load(f)
    return report

def gauge_chart(value, title="Risk Level"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        title={"text": title, "font": {"size": 14, "color": "#4a6277", "family": "Rajdhani"}},
        number={"suffix": "%", "font": {"size": 24, "color": "#c8d8e8", "family": "Rajdhani"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#1b2d44",
                     "tickfont": {"color": "#4a6277", "size": 10}},
            "bar": {"color": "#ff2d5b" if value > 0.5 else "#00ff9d"},
            "bgcolor": "#0d1520",
            "bordercolor": "#1b2d44",
            "steps": [
                {"range": [0, 40],  "color": "rgba(0,255,157,0.08)"},
                {"range": [40, 70], "color": "rgba(255,184,0,0.08)"},
                {"range": [70, 100],"color": "rgba(255,45,91,0.08)"},
            ],
            "threshold": {
                "line": {"color": "#00d4ff", "width": 2},
                "thickness": 0.75,
                "value": 50
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40, b=20, l=20, r=20),
        height=200,
        font_color="#c8d8e8"
    )
    return fig

def model_comparison_chart(all_results):
    models  = list(all_results.keys())
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    colors  = ["#00d4ff", "#00ff9d", "#ffb800", "#ff2d5b"]

    fig = go.Figure()
    for i, m in enumerate(metrics):
        vals = [all_results[mdl][m] for mdl in models]
        fig.add_trace(go.Bar(
            name=m.replace("_", " ").title(),
            x=models, y=vals,
            marker_color=colors[i],
            opacity=0.85,
        ))
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(color="#c8d8e8", size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(tickfont=dict(color="#c8d8e8"), gridcolor="#1b2d44"),
        yaxis=dict(tickfont=dict(color="#c8d8e8"), gridcolor="#1b2d44",
                   range=[0, 1.05]),
        margin=dict(t=20, b=10, l=10, r=10),
        height=260,
        font_family="Rajdhani",
    )
    return fig

def scatter_preview():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH).sample(min(300, 500))
    df["Risk"] = df["label"].map({0: "Safe", 1: "Near-Miss Risk"})
    fig = px.scatter(
        df, x="speed", y="distance", color="Risk",
        color_discrete_map={"Safe": "#00ff9d", "Near-Miss Risk": "#ff2d5b"},
        opacity=0.65,
        labels={"speed": "Speed (km/h)", "distance": "Distance (m)"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,21,32,0.5)",
        legend=dict(font=dict(color="#c8d8e8"), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#1b2d44", tickfont=dict(color="#c8d8e8")),
        yaxis=dict(gridcolor="#1b2d44", tickfont=dict(color="#c8d8e8")),
        margin=dict(t=10, b=10, l=10, r=10),
        height=260,
        font_family="Rajdhani",
    )
    return fig


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    # Ensure model is ready
    with st.spinner("⚙️  Initializing neural core..."):
        report = ensure_model()

    best_model   = report.get("best_model", "N/A")
    all_results  = report.get("all_results", {})

    # ── Sidebar ────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 1rem 0 1.5rem'>
          <div style='font-family:Rajdhani;font-size:1.5rem;font-weight:700;
                      background:linear-gradient(135deg,#00d4ff,#00ff9d);
                      -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
            🛡️ NearMiss AI
          </div>
          <div style='font-family:Share Tech Mono;font-size:0.65rem;
                      color:#4a6277;letter-spacing:3px;margin-top:4px;'>
            SMART DRIVING ASSISTANT
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<p class="section-label">ACTIVE MODEL</p>', unsafe_allow_html=True)
        st.markdown(f'<div class="model-badge">🤖 {best_model}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<p class="section-label">INPUT PARAMETERS</p>', unsafe_allow_html=True)

        speed = st.slider(
            "🚗 Vehicle Speed (km/h)", 0, 120, 60,
            help="Current vehicle speed in km/h"
        )

        distance = st.number_input(
            "📏 Distance to Obstacle (m)", min_value=0.5, max_value=200.0,
            value=30.0, step=0.5,
            help="Distance from nearest obstacle in metres"
        )

        acceleration = st.number_input(
            "⚡ Acceleration (m/s²)", min_value=-10.0, max_value=10.0,
            value=1.0, step=0.1,
            help="Positive = accelerating, Negative = braking"
        )

        st.markdown("---")
        predict_btn = st.button("🔍  ANALYZE RISK")

        st.markdown("---")
        if st.button("🔄  Retrain Models"):
            with st.spinner("Retraining all models..."):
                train_and_evaluate()
                st.cache_resource.clear()
            st.success("Models retrained successfully!")
            st.rerun()

        st.markdown("""
        <div style='margin-top:2rem;font-family:Share Tech Mono;
                    font-size:0.62rem;color:#2a3d52;text-align:center;'>
          DATA MINING · ML v1.0<br>
          Decision Tree · KNN · Naive Bayes
        </div>
        """, unsafe_allow_html=True)

    # ── Header ─────────────────────────────────
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.markdown("""
        <div style='margin-bottom:1.5rem;'>
          <p class='title-main'>NEAR-MISS ACCIDENT PREDICTION SYSTEM</p>
          <p class='subtitle'>◈ Data Mining · Machine Learning · Real-Time Risk Analysis ◈</p>
        </div>
        """, unsafe_allow_html=True)
    with col_t2:
        st.markdown("""
        <div class='card' style='text-align:center;margin-top:0.3rem;padding:0.9rem;'>
          <div class='section-label'>SYSTEM STATUS</div>
          <div style='color:#00ff9d;font-family:Share Tech Mono;font-size:0.9rem;
                      margin-top:6px;'>● ONLINE</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Current readings bar ────────────────────
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f"""
        <div class='card' style='text-align:center;padding:1rem;'>
          <div class='section-label'>SPEED</div>
          <div style='font-family:Rajdhani;font-size:2.2rem;font-weight:700;
                      color:#00d4ff;'>{speed}</div>
          <div style='color:#4a6277;font-size:0.75rem;'>km/h</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""
        <div class='card' style='text-align:center;padding:1rem;'>
          <div class='section-label'>DISTANCE</div>
          <div style='font-family:Rajdhani;font-size:2.2rem;font-weight:700;
                      color:#00ff9d;'>{distance:.1f}</div>
          <div style='color:#4a6277;font-size:0.75rem;'>metres</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        accel_color = "#ff2d5b" if acceleration > 3 else "#ffb800" if acceleration > 0 else "#00ff9d"
        st.markdown(f"""
        <div class='card' style='text-align:center;padding:1rem;'>
          <div class='section-label'>ACCELERATION</div>
          <div style='font-family:Rajdhani;font-size:2.2rem;font-weight:700;
                      color:{accel_color};'>{acceleration:+.1f}</div>
          <div style='color:#4a6277;font-size:0.75rem;'>m/s²</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # ── Main columns ───────────────────────────
    col_left, col_right = st.columns([1, 1], gap="large")

    # ── LEFT: Status output ────────────────────
    with col_left:
        st.markdown('<p class="section-label">▸ PREDICTION OUTPUT</p>', unsafe_allow_html=True)

        if "result" not in st.session_state:
            st.session_state.result = None

        if predict_btn:
            with st.spinner("Running data mining analysis..."):
                time.sleep(0.4)   # brief pause for effect
                label, confidence, risk_prob, safe_speed = predict(distance, speed, acceleration)
                st.session_state.result = (label, confidence, risk_prob, safe_speed)

        result = st.session_state.result

        if result is None:
            st.markdown("""
            <div class='status-idle'>
              <div style='font-size:3rem;margin-bottom:0.5rem;'>🛡️</div>
              <div class='big-status-text' style='color:#4a6277;'>AWAITING INPUT</div>
              <div style='color:#2a3d52;font-family:Share Tech Mono;
                          font-size:0.75rem;margin-top:0.5rem;'>
                Adjust parameters and click ANALYZE RISK
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            label, confidence, risk_prob, safe_speed = result

            if label == 0:
                st.markdown(f"""
                <div class='status-safe'>
                  <div style='font-size:3.5rem;'>✅</div>
                  <div class='big-status-text' style='color:#00ff9d;'>SAFE</div>
                  <div style='font-family:Share Tech Mono;font-size:0.8rem;
                              color:#4a8870;margin-top:0.4rem;letter-spacing:2px;'>
                    NO IMMEDIATE RISK DETECTED
                  </div>
                  <div style='margin-top:1rem;font-family:Rajdhani;
                              font-size:1.4rem;color:#00d4ff;'>
                    Confidence: {confidence:.1%}
                  </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='status-risk'>
                  <div style='font-size:3.5rem;'>⚠️</div>
                  <div class='big-status-text' style='color:#ff2d5b;'>NEAR-MISS RISK</div>
                  <div style='font-family:Share Tech Mono;font-size:0.8rem;
                              color:#cc2244;margin-top:0.4rem;letter-spacing:2px;'>
                    COLLISION RISK DETECTED — TAKE ACTION
                  </div>
                  <div style='margin-top:1rem;font-family:Rajdhani;
                              font-size:1.4rem;color:#ff8080;'>
                    Confidence: {confidence:.1%}
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # Risk probability gauge
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            st.plotly_chart(gauge_chart(risk_prob, "Risk Probability"), use_container_width=True)

            # Safe speed suggestion
            if label == 1 and safe_speed is not None:
                reduction = max(0, speed - safe_speed)
                st.markdown(f"""
                <div class='card' style='border-color:#ff2d5b;margin-top:0.5rem;'>
                  <div class='section-label' style='color:#ff6b6b;'>⚡ AUTO SAFETY SUGGESTION</div>
                  <div style='display:flex;justify-content:space-between;
                              align-items:center;margin-top:0.8rem;'>
                    <div style='text-align:center;'>
                      <div style='font-family:Share Tech Mono;font-size:0.7rem;color:#4a6277;'>CURRENT</div>
                      <div style='font-family:Rajdhani;font-size:2rem;
                                  font-weight:700;color:#ff2d5b;'>{speed}</div>
                      <div style='font-size:0.7rem;color:#4a6277;'>km/h</div>
                    </div>
                    <div style='font-size:2rem;color:#ffb800;'>→</div>
                    <div style='text-align:center;'>
                      <div style='font-family:Share Tech Mono;font-size:0.7rem;color:#4a6277;'>SAFE SPEED</div>
                      <div style='font-family:Rajdhani;font-size:2rem;
                                  font-weight:700;color:#00ff9d;'>{safe_speed:.0f}</div>
                      <div style='font-size:0.7rem;color:#4a6277;'>km/h</div>
                    </div>
                    <div style='text-align:center;'>
                      <div style='font-family:Share Tech Mono;font-size:0.7rem;color:#4a6277;'>REDUCE BY</div>
                      <div style='font-family:Rajdhani;font-size:2rem;
                                  font-weight:700;color:#ffb800;'>-{reduction:.0f}</div>
                      <div style='font-size:0.7rem;color:#4a6277;'>km/h</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── RIGHT: Model metrics + charts ─────────
    with col_right:
        st.markdown('<p class="section-label">▸ SYSTEM ANALYTICS</p>', unsafe_allow_html=True)

        if all_results:
            st.markdown(f"""
            <div class='card' style='padding:0.8rem 1.2rem;margin-bottom:0.6rem;'>
              <div class='section-label'>BEST MODEL SELECTED</div>
              <div style='font-family:Rajdhani;font-size:1.6rem;
                          font-weight:700;color:#00d4ff;margin-top:4px;'>
                🏆 {best_model}
              </div>
              <div style='font-family:Share Tech Mono;font-size:0.75rem;
                          color:#4a6277;margin-top:4px;'>
                Selected by highest F1-Score across 5-fold cross-validation
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Model comparison chart
            st.markdown('<p class="section-label">MODEL PERFORMANCE COMPARISON</p>', unsafe_allow_html=True)
            st.plotly_chart(model_comparison_chart(all_results), use_container_width=True)

            # Metric table
            rows = []
            for mname, mvals in all_results.items():
                star = " ⭐" if mname == best_model else ""
                rows.append({
                    "Model": mname + star,
                    "Accuracy":  f"{mvals['accuracy']:.3f}",
                    "Precision": f"{mvals['precision']:.3f}",
                    "Recall":    f"{mvals['recall']:.3f}",
                    "F1":        f"{mvals['f1_score']:.3f}",
                    "CV-F1":     f"{mvals['cv_f1']:.3f}",
                })
            df_metrics = pd.DataFrame(rows).set_index("Model")
            st.dataframe(df_metrics, use_container_width=True)

    # ── Bottom row: scatter + dataset info ─────
    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    col_b1, col_b2 = st.columns([3, 2], gap="large")

    with col_b1:
        st.markdown('<p class="section-label">▸ DATASET DISTRIBUTION (Speed vs Distance)</p>', unsafe_allow_html=True)
        scatter = scatter_preview()
        if scatter:
            st.plotly_chart(scatter, use_container_width=True)

    with col_b2:
        st.markdown('<p class="section-label">▸ ABOUT THIS SYSTEM</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class='card'>
          <div style='font-family:Share Tech Mono;font-size:0.72rem;
                      color:#4a6277;line-height:2;'>
            <span style='color:#00d4ff;'>▸ ALGORITHM</span><br>
            &nbsp;&nbsp;Decision Tree · KNN · Naive Bayes<br><br>
            <span style='color:#00d4ff;'>▸ FEATURES</span><br>
            &nbsp;&nbsp;Speed · Distance · Acceleration<br><br>
            <span style='color:#00d4ff;'>▸ OUTPUT</span><br>
            &nbsp;&nbsp;Safe / Near-Miss Risk + Probability<br><br>
            <span style='color:#00d4ff;'>▸ SAFETY</span><br>
            &nbsp;&nbsp;Auto Safe-Speed Recommendation<br><br>
            <span style='color:#00d4ff;'>▸ DATASET</span><br>
            &nbsp;&nbsp;500 synthetic driving scenarios<br>
            &nbsp;&nbsp;Physics-based risk labeling
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Footer ─────────────────────────────────
    st.markdown("""
    <div style='margin-top:2rem;text-align:center;
                font-family:Share Tech Mono;font-size:0.65rem;
                color:#1b2d44;letter-spacing:2px;'>
      NEAR-MISS ACCIDENT PREDICTION SYSTEM · DATA MINING PROJECT ·
      DECISION TREE | KNN | NAIVE BAYES
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

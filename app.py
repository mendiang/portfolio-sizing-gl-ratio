import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import yfinance as yf
import numpy as np
import plotly.graph_objects as go


# 1. KONFIGURASI & FUNGSI DATA (API Kurs)
st.set_page_config(page_title="GL Ratio Portofolio", layout="wide")

@st.cache_data(ttl=3600)  # Data disimpan selama 1 jam agar hemat kuota API
def get_exchange_rate():
    """Mengambil kurs USD ke IDR terbaru."""
    try:
        # Menggunakan API gratis dari exchangerate-api.com
        url = "https://open.er-api.com/v6/latest/USD"
        response = requests.get(url)
        data = response.json()
        return data['rates']['IDR']
    except:
        return 15500.0  # Angka cadangan jika internet bermasalah

# 2. CORE LOGIC
def calculate_sizing(p_win: float, gain: float, p_loss: float, loss: float) -> float:
    """Menghitung Sizing berdasarkan GL Ratio."""
    expected_gain = p_win * gain
    expected_loss = p_loss * abs(loss)
    
    if (expected_gain + expected_loss) == 0:
        return 0.0
    
    sizing = (expected_gain - expected_loss) / (expected_gain + expected_loss)
    return max(0.0, sizing) # Menghindari angka negatif untuk sizing

def run_monte_carlo(mu, sigma, current_price, target_profit_pct, days=21, sims=5000):
    """Simulasi Monte Carlo untuk memprediksi probabilitas menang/kalah."""
    # Simulasi return harian
    daily_returns = np.random.normal(mu, sigma, (days, sims))
    
    # Proyeksi harga
    price_paths = current_price * np.exp(np.cumsum(daily_returns, axis=0))
    final_prices = price_paths[-1]
    
    # Hitung statistik
    target_price = current_price * (1 + target_profit_pct)
    wins = final_prices[final_prices > target_price]
    losses = final_prices[final_prices <= target_price]
    
    p_win = len(wins) / sims
    avg_gain = (wins.mean() - current_price) / current_price if len(wins) > 0 else 0
    avg_loss = (current_price - losses.mean()) / current_price if len(losses) > 0 else 0
    
    return p_win, avg_gain, avg_loss, price_paths

def format_currency(amount: float, currency_type: str):
    """Format angka menjadi Rupiah atau Dollar."""
    if currency_type == "IDR":
        return f"Rp {amount:,.0f}".replace(",", ".")
    return f"$ {amount:,.2f}"

# 3. MAIN APP
def main():
    st.title("📊 Portofolio Optimizer (GL Ratio)")

     # Ambil kurs otomatis
    kurs = get_exchange_rate()

    # --- SIDEBAR KONFIGURASI ---
    st.sidebar.header("⚙️ Pengaturan Modal")
    currency_choice = st.sidebar.radio("Pilih Mata Utama", ["IDR", "USD"])
    
    if currency_choice == "IDR":
        modal_input = st.sidebar.number_input("Total Modal (Rp)", value=10_000_000, step=1_000_000)
        modal_usd = modal_input / kurs
        modal_idr = modal_input
    else:
        modal_input = st.sidebar.number_input("Total Modal ($)", value=5000, step=100)
        modal_idr = modal_input * kurs
        modal_usd = modal_input

    # Tampilkan konversi di sidebar
    st.sidebar.info(f"""
    **Hasil Konversi:**
    - USD: {format_currency(modal_usd, 'USD')}
    - IDR: {format_currency(modal_idr, 'IDR')}
    *(Kurs: 1 USD = Rp {kurs:,.0f})*
    """)

    num_assets = st.sidebar.slider("Jumlah Aset", 1, 5, 3)

    results = []

    # --- BAGIAN 1: ANALISIS ASET ---
    st.header("1. Analisis Aset")
    for i in range(1, num_assets + 1):
        with st.expander(f"Aset {i}: Pengaturan Simulasi", expanded=True):
            col_cfg, col_vis = st.columns([1, 2])
            
            with col_cfg:
                name = st.text_input(f"Ticker (Yahoo Finance)", value="BTC-USD", key=f"name{i}")
                st.write("**Setting Monte Carlo:**")
                c_days, c_sims = st.columns(2)
                sim_days = c_days.number_input(f"Hari Ke Depan", 1, 365, 30, key=f"d{i}")
                sim_count = c_sims.number_input(f"Jumlah Skenario", 100, 10000, 2000, step=100, key=f"s{i}")
                target_pct = st.number_input(f"Target Profit (%)", 0.1, 1000.0, 15.0, key=f"t{i}") / 100
                
                # Data Fetching
                ticker_data = yf.Ticker(name)
                hist = ticker_data.history(period="1y")
                
                if not hist.empty:
                    daily_ret = hist['Close'].pct_change().dropna()
                    mu, sigma = daily_ret.mean(), daily_ret.std()
                    curr_p = hist['Close'].iloc[-1]
                            
                    # RUN SIMULATION
                    pw, ag, al, paths = run_monte_carlo(mu, sigma, curr_p, target_pct, sim_days, sim_count)
                    
                    st.success(f"Prob. Win: {pw*100:.1f}%")
                    st.success(f"Expected. Gain: {ag*100:.1f}%")
                    st.success(f"Expected. Loss: {al*100:.1f}%")

                    # --- LOGIKA AUTO-SYNC (KUNCI PERUBAHAN) ---
                    # Kita cek apakah data MC baru berbeda dengan yang ada di state. Jika ya, timpa state-nya.
                    if f"last_ticker_{i}" not in st.session_state or st.session_state[f"last_ticker_{i}"] != name + str(target_pct):
                        st.session_state[f"pwf{i}"] = float(pw)
                        st.session_state[f"gf{i}"] = float(ag * 100)
                        st.session_state[f"lf{i}"] = float(al * 100)
                        st.session_state[f"last_ticker_{i}"] = name + str(target_pct)
                    
                    # Widget menggunakan nilai dari session_state
                    pw_f = st.slider("Adjust Prob. Win", 0.0, 1.0, key=f"pwf{i}")
                    g_f = st.number_input("Adjust Gain (%)", key=f"gf{i}") / 100
                    l_f = st.number_input("Adjust Loss (%)", key=f"lf{i}") / 100
                else:
                    st.error("Data tidak ditemukan.")
                    continue

            with col_vis:
                # --- VISUALISASI INFORMATIF ---
                fig = go.Figure()
                
                # Plot 30 sampel skenario
                sample_size = min(sim_count, 30)
                indices = np.random.choice(sim_count, sample_size, replace=False)
                
                for idx in indices:
                    f_ret = (paths[-1, idx] - curr_p) / curr_p
                    color = "rgba(0, 255, 127, 0.2)" if f_ret >= target_pct else "rgba(255, 99, 132, 0.2)"
                    fig.add_trace(go.Scatter(y=paths[:, idx], mode='lines', line=dict(color=color, width=1), 
                                             name=f"Ret: {f_ret*100:+.1f}%", showlegend=False))

                # Garis Statistik
                fig.add_trace(go.Scatter(y=np.median(paths, axis=1), line=dict(color='white', width=3, dash='dash'), name="MEDIAN"))
                fig.add_trace(go.Scatter(y=np.percentile(paths, 90, axis=1), line=dict(color='cyan', width=2), name="TOP 10%"))
                fig.add_trace(go.Scatter(y=np.percentile(paths, 10, axis=1), line=dict(color='orange', width=2), name="BOTTOM 10%"))
                
                # Target Line
                fig.add_hline(y=curr_p * (1 + target_pct), line_dash="dot", line_color="yellow", annotation_text="TARGET")

                fig.update_layout(title=f"Proyeksi {name} ({sim_days} Hari)", hovermode="x unified", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)

            # Hitung GL Ratio
            sizing_ratio = calculate_sizing(pw_f, g_f, (1 - pw_f), l_f)
            results.append({
                "Aset": name,
                "Ratio": sizing_ratio,
            })

    # --- 2. RINGKASAN FINAL ---
    st.divider()
    if results:
        df = pd.DataFrame(results)
        total_r = df["Ratio"].sum()
        modal_base = modal_idr if currency_choice == "IDR" else modal_usd

        if total_r > 0:
            df["Alokasi (%)"] = (df["Ratio"] / total_r) * 100
            df["Nilai Tunai"] = (df["Alokasi (%)"] / 100) * modal_base
            
            st.header("2. Alokasi Portofolio Berdasarkan Simulasi")
            
            # Tampilan Tabel Cantik
            df_table = df.copy()
            df_table["Nilai Tunai"] = df_table["Nilai Tunai"].apply(lambda x: format_currency(x, currency_choice))
            st.table(df_table)

            # Chart Final
            st.plotly_chart(px.pie(df, values="Alokasi (%)", names="Aset", hole=0.5, title="Komposisi Akhir Modal"))
        else:
            st.error("Risiko terlalu tinggi. Pertahankan modal Anda dalam bentuk Cash.")

if __name__ == "__main__":
    main()
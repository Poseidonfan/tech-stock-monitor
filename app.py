import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- 页面配置 ---
st.set_page_config(layout="wide", page_title="Tech Trend Monitor", page_icon="📈")

# --- CSS样式优化 ---
st.markdown("""
<style>
    .metric-card {
        background-color: #0e1117;
        border: 1px solid #303030;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .big-font { font-size: 24px !important; font-weight: bold; }
    .stMetric { text-align: center; }
</style>
""", unsafe_allow_html=True)

# --- 1. 数据获取模块 ---
@st.cache_data(ttl=3600)  # 缓存1小时
def get_data():
    # 定义核心代码
    tickers = {
        'Core': 'QQQ',       # 纳指100 ETF
        'Market': 'SPY',     # 标普500
        'Tech_Sector': 'XLK', # 科技板块
        'Semis': 'SMH',      # 半导体
        'Software': 'IGV',   # 软件
        'SmallCap': 'IWM',   # 罗素2000
        'VIX': '^VIX',       # 恐慌指数
        'Rates': '^TNX',     # 10年期美债收益率
        'Bonds': 'HYG'       # 高收益债
    }
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=500) # 获取足够计算200日均线的数据
    
    data = {}
    for key, ticker in tickers.items():
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if not df.empty:
                # 扁平化 MultiIndex 列名 (yfinance 更新后的处理)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[key] = df
        except Exception as e:
            st.error(f"Error fetching {ticker}: {e}")
    
    return data

# --- 2. 信号计算引擎 ---
def calculate_signals(data):
    if 'Core' not in data:
        return None

    qqq = data['Core'].copy()
    spy = data['Market']
    vix = data['VIX']
    tnx = data['Rates']
    smh = data['Semis']
    
    # 2.1 技术指标计算
    qqq['MA50'] = qqq['Close'].rolling(window=50).mean()
    qqq['MA200'] = qqq['Close'].rolling(window=200).mean()
    
    # RSI
    delta = qqq['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    qqq['RSI'] = 100 - (100 / (1 + rs))
    
    current_price = qqq['Close'].iloc[-1]
    ma50 = qqq['MA50'].iloc[-1]
    ma200 = qqq['MA200'].iloc[-1]
    prev_ma50 = qqq['MA50'].iloc[-10] # 10天前的50日线，用于看斜率
    
    # 2.2 打分逻辑 (总分 100 分)
    score = 0
    explanations = []
    
    # --- A. 趋势 (Trend) - 权重 40% ---
    trend_score = 0
    # 价格在 200 日线上 (长期牛熊分界)
    if current_price > ma200:
        trend_score += 15
        explanations.append("✅ 价格位于 200 日均线上方 (长期趋势向上)")
    else:
        explanations.append("⚠️ 价格跌破 200 日均线 (长期趋势受损)")

    # 价格在 50 日线上 (中期趋势)
    if current_price > ma50:
        trend_score += 10
        explanations.append("✅ 价格位于 50 日均线上方 (中期强势)")
    
    # 50日均线斜率向上
    if ma50 > prev_ma50:
        trend_score += 10
        explanations.append("✅ 50 日均线斜率向上")
    
    # 金叉 (50 > 200)
    if ma50 > ma200:
        trend_score += 5
        explanations.append("✅ 均线多头排列 (50 > 200)")
        
    score += trend_score

    # --- B. 动量 & 相对强弱 (Momentum) - 权重 30% ---
    mom_score = 0
    rsi_val = qqq['RSI'].iloc[-1]
    
    # RSI 逻辑
    if 50 <= rsi_val <= 75:
        mom_score += 10
        explanations.append(f"✅ RSI ({rsi_val:.1f}) 处于健康多头区间")
    elif rsi_val > 75:
        mom_score += 5
        explanations.append(f"⚠️ RSI ({rsi_val:.1f}) 超买，短期需警惕回调")
    elif rsi_val < 30:
        mom_score += 0 # 超卖有时候是机会，但趋势上是弱势
        explanations.append(f"⚠️ RSI ({rsi_val:.1f}) 超卖")
    else:
        mom_score += 5 # 中性

    # 相对强弱 (QQQ vs SPY)
    rs_ratio_curr = (qqq['Close'] / spy['Close']).iloc[-1]
    rs_ratio_prev = (qqq['Close'] / spy['Close']).iloc[-20]
    if rs_ratio_curr > rs_ratio_prev:
        mom_score += 10
        explanations.append("✅ 科技股相对大盘走强 (RS Line 上升)")
    else:
        explanations.append("⚠️ 科技股相对大盘走弱")
        
    # 半导体领涨 (SMH vs QQQ)
    semi_ratio_curr = (smh['Close'] / qqq['Close']).iloc[-1]
    semi_ratio_prev = (smh['Close'] / qqq['Close']).iloc[-10]
    if semi_ratio_curr > semi_ratio_prev:
        mom_score += 10
        explanations.append("✅ 攻击性板块(半导体)领涨")
        
    score += mom_score

    # --- C. 宏观 & 风险 (Macro/Risk) - 权重 30% ---
    macro_score = 0
    vix_val = vix['Close'].iloc[-1]
    tnx_val = tnx['Close'].iloc[-1]
    tnx_prev = tnx['Close'].iloc[-20]
    
    # VIX 环境
    if vix_val < 20:
        macro_score += 15
        explanations.append(f"✅ 市场恐慌指数低 (VIX={vix_val:.2f})")
    elif vix_val < 25:
        macro_score += 5
        explanations.append(f"⚠️ 市场波动加剧 (VIX={vix_val:.2f})")
    else:
        macro_score -= 10 # 极度恐慌扣分
        explanations.append(f"🛑 市场极度恐慌 (VIX={vix_val:.2f})")
        
    # 利率环境
    if tnx_val < tnx_prev: # 利率回落
        macro_score += 15
        explanations.append("✅ 10年期美债收益率回落/稳定")
    elif tnx_val > 4.5: # 高利率警戒线
        macro_score -= 5
        explanations.append("🛑 长端利率过高，压制科技股估值")
    else:
        macro_score += 5 # 利率温和
    
    score += macro_score
    
    # 修正总分范围 0-100
    score = max(0, min(100, score))
    
    # 定义信号
    if score >= 70:
        signal = "Bullish (看多)"
        color = "green"
    elif score >= 40:
        signal = "Neutral (震荡/中性)"
        color = "orange"
    else:
        signal = "Bearish (看空/防御)"
        color = "red"
        
    return {
        "score": score,
        "signal": signal,
        "color": color,
        "explanations": explanations,
        "metrics": {
            "price": current_price,
            "rsi": rsi_val,
            "vix": vix_val,
            "tnx": tnx_val,
            "ma50": ma50,
            "ma200": ma200
        },
        "history": qqq
    }

# --- 3. 仪表盘绘制 ---
def plot_gauge(score):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "科技股多空信心指数", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "white", 'thickness': 0.1},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': '#ff4b4b'},
                {'range': [40, 70], 'color': '#ffa421'},
                {'range': [70, 100], 'color': '#21c354'}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': score}
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"})
    return fig

# --- 4. 主程序入口 ---
def main():
    st.title("🛡️ 科技股中期趋势监控 (QQQ Trend Monitor)")
    st.markdown("基于 **趋势 + 动量 + 宏观因子** 的 1-3 个月概率判断系统")
    
    # 侧边栏
    with st.sidebar:
        st.header("关于系统")
        st.info("""
        **目标**：判断 QQQ 未来 1-3 个月趋势。
        
        **核心因子**：
        1. **趋势**: 50/200 日均线位置与斜率
        2. **动量**: RSI, 相对强弱(QQQ vs SPY)
        3. **宏观**: VIX, 10年期美债收益率
        
        **更新频率**：每日收盘后
        """)
        if st.button("🔄 刷新数据"):
            st.cache_data.clear()
            st.rerun()

    # 获取数据
    with st.spinner('正在从 Yahoo Finance 获取最新数据...'):
        data = get_data()
    
    if not data:
        st.error("数据获取失败，请稍后重试。")
        return

    # 计算结果
    result = calculate_signals(data)
    
    if result:
        # --- 第一行：仪表盘与核心结论 ---
        col1, col2 = st.columns([1, 1.5])
        
        with col1:
            st.plotly_chart(plot_gauge(result['score']), use_container_width=True)
            
            # 显示大号信号文字
            st.markdown(f"""
            <div style="text-align: center; color: {result['color']}; margin-top: -20px;">
                <h1>{result['signal']}</h1>
                <h3>信心分数: {result['score']:.0f}/100</h3>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.subheader("📊 关键因子分析")
            for exp in result['explanations']:
                st.write(exp)
            
            st.markdown("---")
            # 关键数据指标
            m = result['metrics']
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("QQQ 现价", f"{m['price']:.2f}")
            c2.metric("RSI (14)", f"{m['rsi']:.1f}", delta_color="off")
            c3.metric("VIX (恐慌)", f"{m['vix']:.2f}", delta="-Low" if m['vix']<20 else "+High")
            c4.metric("10Y 美债", f"{m['tnx']:.2f}%")

        # --- 第二行：价格走势图 ---
        st.subheader("📈 QQQ 趋势与均线结构")
        
        df_chart = result['history'][-250:] # 只看最近一年
        
        fig = go.Figure()
        
        # K线
        fig.add_trace(go.Candlestick(x=df_chart.index,
                        open=df_chart['Open'],
                        high=df_chart['High'],
                        low=df_chart['Low'],
                        close=df_chart['Close'],
                        name='QQQ Price'))
        
        # 均线
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MA50'], line=dict(color='orange', width=1.5), name='50日均线'))
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MA200'], line=dict(color='blue', width=2), name='200日均线'))
        
        fig.update_layout(
            height=500,
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            title="QQQ Daily Chart (Last 1 Year)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # --- 第三行：辅助数据 ---
        with st.expander("🔎 查看更多详细数据 (相对强弱/板块)"):
            c1, c2 = st.columns(2)
            with c1:
                st.write("**科技板块 vs 大盘 (XLK/SPY)**")
                ratio = data['Tech_Sector']['Close'] / data['Market']['Close']
                st.line_chart(ratio[-120:])
                st.caption("上升代表科技股跑赢大盘")
            with c2:
                st.write("**半导体 vs 科技 (SMH/XLK)**")
                ratio_semi = data['Semis']['Close'] / data['Tech_Sector']['Close']
                st.line_chart(ratio_semi[-120:])
                st.caption("上升代表攻击性更强的半导体领涨")

if __name__ == "__main__":
    main()
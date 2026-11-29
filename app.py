"""Streamlit 台股 LSTM 研究儀表板。啟動：python -m streamlit run app.py"""
from datetime import date
from pathlib import Path
import re
import json
import pandas as pd
import streamlit as st
from dashboard_engine import train, load_results
from charts import candles, forecast_chart, loss_chart, scatter_chart, signal_chart

from streamlit.runtime.scriptrunner import get_script_run_ctx
if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit('請使用 python -m streamlit run app.py 啟動')

st.set_page_config(page_title='Taiwan LSTM | 股票研究儀表板', page_icon='📈', layout='wide')
ROOT = Path(__file__).resolve().parent
page = st.sidebar.radio('功能', ['全上市 AI 掃描', '單一股票分析'])
if page == '全上市 AI 掃描':
    from market_page import render
    render(ROOT)
    st.stop()
else:
    st.title('台股 LSTM｜股票研究儀表板')
st.caption('日線資料 · 下一交易日還原價格報酬率預測 · 70/15/15 時間序列切分')

# 只在按下按鈕時訓練；修改圖表日期不會重新訓練。
with st.sidebar:
    st.header('模型設定')
    mode = st.radio('資料來源', ['重新訓練模型','讀取 V2 訓練結果'])
    if mode == '重新訓練模型':
        with st.form('train_form'):
            symbol = st.text_input('股票代號', '2330.TW', help='上市 .TW；上櫃 .TWO，例如 6488.TWO')
            start = st.date_input('歷史資料起始日', date(2019,1,1), min_value=date(2000,1,1), max_value=date.today())
            lags = st.slider('時間視窗（交易日）', 10, 90, 30, 5)
            epochs = st.slider('最大訓練 Epochs', 10, 200, 100, 10)
            batch_size = st.selectbox('Batch size', [16,32,64], index=1)
            run = st.form_submit_button('開始訓練與分析', type='primary', use_container_width=True)
        if run:
            symbol = symbol.strip().upper()
            if re.fullmatch(r'[0-9A-Z]{4,6}\.(TW|TWO)', symbol) is None:
                st.error('請輸入有效格式，如 2330.TW 或 6488.TWO。')
            else:
                bar = st.progress(0.0, text='初始化模型…')
                try:
                    result = train(symbol, str(start), lags, epochs, batch_size,
                                   lambda value,message: bar.progress(value,text=message))
                    st.session_state['result'] = result
                    st.session_state['view_id'] = st.session_state.get('view_id',0)+1
                    st.success('訓練完成')
                except Exception as e:
                    st.error(f'訓練失敗：{e}')
                    st.caption('如已有先前結果，下方仍保留上一次成功的分析。')
                finally:
                    bar.empty()
    else:
        folder = st.text_input('結果資料夾', str(ROOT/'lstm_results'), help='輸入原 V2 程式輸出的 lstm_results 完整路徑')
        if st.button('載入結果', type='primary', use_container_width=True):
            try:
                st.session_state['result'] = load_results(folder)
                st.session_state['view_id'] = st.session_state.get('view_id',0)+1
                st.success('已載入結果')
            except Exception as e:
                st.error(f'載入失敗：{e}')
    st.divider()
    st.caption('Yahoo Finance 日線（auto_adjust=True）。保守排除台北當日行情，即使已收盤。圖表紅漲綠跌；研究用途，不是即時報價。')

r = st.session_state.get('result')
if r is None:
    st.info('請在左側輸入股票代號並開始訓練，或讀取原本 V2 的結果資料夾。')
    st.markdown('**網頁內容**：還原 K 線與均線、成交量、下一交易日預測、樣本外預測與實際值、訊號閾值、訓練損失、基準模型比較、CSV 匯出。')
    st.caption('目前尚無模型結果，因此不顯示虛構行情或預測。')
    st.stop()

if r is None:
    raise SystemExit('請使用 python -m streamlit run app.py 啟動')
p = r['predictions']; report = r['metrics']; m = report['LSTM']; threshold = report['threshold_pct']
def pct(v): return '—' if v is None else f'{v:.2f}%'
st.subheader(r['symbol'] or '已匯入的 V2 結果（原始 CSV 未記錄股票代號）')
st.caption(f"測試期間：{p.index[0].date()} ～ {p.index[-1].date()}｜共 {len(p)} 個交易日" + (f"｜運算裝置：{r['device']}" if r['device'] else ''))
if r['forecast'] is not None:
    f = r['forecast']; close = r['last_close']
    label = '看多' if f*100 > threshold else '看空' if f*100 < -threshold else '中立'
    st.markdown('#### 次一交易日預測')
    st.caption(f"最後可用資料日：{r['last_date']}｜模型推估，非即時成交價")
    a,b,c,d = st.columns(4)
    a.metric('最後還原收盤價', f'{close:,.2f}')
    b.metric('推估報酬率', f'{f:+.2%}')
    c.metric('推估還原收盤價', f'{close*(1+f):,.2f}')
    d.metric('研究訊號',label, help=f'驗證集選定閾值 ±{threshold:.2f}%')
else:
    st.caption('匯入模式只有歷史測試資料，無次一交易日預測與完整 OHLCV。重新訓練即可顯示。')

st.markdown('#### 完整測試集績效')
a,b,c,d = st.columns(4)
a.metric('有效訊號方向準確率', pct(m['active_direction_pct']), help='只計算非中立訊號，並非交易勝率')
b.metric('訊號覆蓋率', pct(m['coverage_pct']))
c.metric('RMSE（百分點）', f"{m['RMSE_pct_points']:.3f}")
d.metric('MAE（百分點）', f"{m['MAE_pct_points']:.3f}")
st.caption(f"有效訊號 {m['active_count']} 筆｜看多 {m['up_signals']} 筆｜看空 {m['down_signals']} 筆｜驗證集固定閾值 ±{threshold:.2f}%")

market, prediction, diagnostic, detail = st.tabs(['市場行情','預測分析','訓練與評估','資料明細'])
with market:
    if r['quotes'] is not None:
        q = r['quotes'].copy()
        for n in (5,20,60): q[f'MA{n}'] = q.Close.rolling(n).mean()
        days = st.radio('K 線範圍（交易日）',[60,120,250,'全部'],index=1,horizontal=True)
        q = q if days == '全部' else q.tail(days)
        st.plotly_chart(candles(q), use_container_width=True)
        st.caption('均線使用完整歷史資料計算後再裁切；週末與休市日期可能顯示空白。還原價並非歷史實際成交價。')
    else:
        st.info('此模式未提供原始 OHLCV；請重新訓練以查看 K 線。')
with prediction:
    st.markdown('#### 測試集圖表範圍')
    if len(p) > 1:
        span = st.slider('日期區間', min_value=p.index.min().date(),max_value=p.index.max().date(),
                         value=(p.index.min().date(),p.index.max().date()), key=f"date_{st.session_state['view_id']}")
        view = p.loc[str(span[0]):str(span[1])]
    else: view = p
    st.caption('日期篩選只影響下方圖表及明細；上方 KPI 與基準比較固定使用完整測試集。')
    if view.empty:
        st.warning('此日期區間沒有交易日。')
    else:
        st.markdown('#### 實際與預測還原收盤價')
        st.plotly_chart(forecast_chart(view,price=True),use_container_width=True)
        st.caption('每日預測以該日前一交易日實際還原收盤價為基準，不是連續多日遞迴預測。')
        st.markdown('#### 實際與預測每日報酬率')
        st.plotly_chart(forecast_chart(view),use_container_width=True)
        st.markdown('#### 方向訊號與閾值')
        st.plotly_chart(signal_chart(view,threshold),use_container_width=True)
        st.caption('訊號繪在被預測的交易日上，僅代表方向，不代表實際下單或成交。')
with diagnostic:
    left,right = st.columns(2)
    with left:
        st.markdown('#### 訓練／驗證損失')
        st.plotly_chart(loss_chart(r['history']),use_container_width=True)
    with right:
        st.markdown('#### 預測與實際報酬率散點圖')
        st.plotly_chart(scatter_chart(p),use_container_width=True)
    st.markdown('#### 基準模型比較（完整測試集）')
    models = pd.DataFrame({name:report[name] for name in ['LSTM','ZeroReturn','PreviousReturn']}).T
    st.dataframe(models[['RMSE_pct_points','MAE_pct_points','all_direction_pct','active_direction_pct','coverage_pct','active_count']].rename(columns={
        'RMSE_pct_points':'RMSE（百分點）','MAE_pct_points':'MAE（百分點）','all_direction_pct':'全部方向準確率 (%)',
        'active_direction_pct':'有效方向準確率 (%)','coverage_pct':'覆蓋率 (%)','active_count':'有效訊號數'}).style.format(precision=3,na_rep='—'),use_container_width=True)
    st.caption('ZeroReturn 永遠預測 0；PreviousReturn 使用前一交易日報酬率。皆使用相同測試期間及閾值。')
    if r['splits']:
        st.markdown('#### 時間序列切分')
        st.dataframe(pd.DataFrame(r['splits']).T,use_container_width=True)
        st.json(r['params'],expanded=False)
with detail:
    st.markdown('#### 預測明細（圖表選定日期）')
    table = view.copy()
    table['ActualReturn'] *= 100; table['PredictedReturn'] *= 100
    table['Signal'] = table.Signal.map({1:'看多',-1:'看空',0:'中立'})
    st.dataframe(table.rename(columns={'ActualReturn':'實際報酬率 (%)','PredictedReturn':'預測報酬率 (%)','ActualClose':'實際還原收盤價','PredictedClose':'預測還原收盤價','Signal':'研究訊號'}).sort_index(ascending=False),use_container_width=True)
    st.download_button('下載篩選後預測 CSV（報酬率為小數）',view.to_csv().encode('utf-8-sig'),'predictions.csv','text/csv')
    st.download_button('下載完整測試集 CSV（供重新匯入）',p.to_csv().encode('utf-8-sig'),'predictions.csv','text/csv',key='full_csv')
    st.download_button('下載完整測試集績效 JSON',json.dumps(report,ensure_ascii=False,indent=2).encode('utf-8'),'metrics.json','application/json')
    st.download_button('下載訓練歷史 CSV',r['history'].to_csv(index=False).encode('utf-8-sig'),'training_history.csv','text/csv')
st.divider()
st.caption('研究限制：無成交模擬、交易成本、股息現金流與風險管理；方向準確率不能直接解讀為獲利率。')

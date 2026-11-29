"""Streamlit 全上市掃描頁：建立工作、續跑、排行榜及個股圖表。"""
from datetime import date
import pandas as pd
import plotly.express as px
import streamlit as st
from market_engine import (fetch_universe, market_reference, create_run, get_meta,
                           get_rows, pending_codes, run_batch, load_detail)
from charts import candles, forecast_chart, loss_chart, signal_chart

LABELS = {'code':'代號','name':'名稱','industry':'產業','status':'狀態','listed':'上市日期',
          'forecast_pct':'預測報酬率 (%)','close':'最後還原價','predicted_close':'推估還原價',
          'signal':'研究訊號','threshold_pct':'閾值 (%)','direction_pct':'有效方向準確率 (%)',
          'coverage_pct':'覆蓋率 (%)','active_count':'有效訊號數','test_count':'測試樣本數',
          'rmse':'RMSE (百分點)','zero_rmse':'零報酬 RMSE (百分點)','beats_zero':'優於零報酬 RMSE',
          'last_date':'行情日期','fresh':'與市場日期一致','error':'失敗原因'}


def display(frame):
    return frame.rename(columns=LABELS)


def csv(frame):
    return display(frame).to_csv(index=False).encode('utf-8-sig')


def render(root):
    st.title('全上市 AI 股票掃描')
    st.caption('TWSE 上市普通股｜逐檔 LSTM｜日線研究預測，非即時報價或交易回測')
    runs_dir = root/'market_runs'
    runs_dir.mkdir(exist_ok=True)
    with st.expander('建立新掃描工作', expanded=not any(runs_dir.glob('*.sqlite'))):
        st.write('自動擷取官方名單，不限制股票數。每次工作固定名單、行情截止日及模型設定。')
        with st.form('new_market_run'):
            a,b,c = st.columns(3)
            start = a.date_input('歷史起始日',date(2019,1,1),min_value=date(2000,1,1),max_value=date.today())
            lags = b.slider('時間視窗',10,90,30,5)
            epochs = c.slider('最大 Epochs',5,150,20,5)
            a,b = st.columns(2)
            batch_size = a.selectbox('Batch size',[16,32,64,128],index=2)
            pause = b.selectbox('每檔間隔（秒）',[1,2,5],index=0)
            create = st.form_submit_button('取得全上市名單並建立工作',type='primary')
        if create:
            try:
                with st.spinner('取得證交所名單及加權指數參考日期…'):
                    end = str(pd.Timestamp.now(tz='Asia/Taipei').date())
                    rows, source = fetch_universe()
                    reference = market_reference(end)
                    if str(start) >= reference: raise ValueError('歷史起始日必須早於市場參考日期')
                    path = create_run(runs_dir,rows,source,dict(start=str(start),end=end,reference=reference,lags=lags,epochs=epochs,batch_size=batch_size,pause=pause))
                    st.session_state['market_run_name'] = path.name
                st.success(f'已建立工作：{len(rows)} 檔普通股')
            except Exception as exc:
                st.error(str(exc))
    paths = sorted(runs_dir.glob('*.sqlite'),reverse=True)
    if not paths:
        st.info('先建立掃描工作，取得上市普通股清單。尚未有任何預測資料。')
        return
    names = [p.name for p in paths]
    if st.session_state.get('market_run_name') not in names:
        st.session_state['market_run_name'] = names[0]
    name = st.selectbox('選擇掃描工作',names,key='market_run_name')
    path = runs_dir/name
    try:
        meta = get_meta(path)
        rows = pd.DataFrame(get_rows(path))
    except Exception as exc:
        st.error(f'無法讀取工作：{exc}'); return
    st.caption(f"名單：{meta['universe_count']} 檔｜市場參考日：{meta['reference']}（Yahoo ^TWII）｜截止日（不含）：{meta['end']}｜起始日：{meta['start']}｜視窗：{meta['lags']}｜Epochs：{meta['epochs']}｜Batch：{meta['batch_size']}")
    st.caption('官方名單：'+meta['source']+'；市場參考日來自 Yahoo Finance 加權指數，並非官方交易日曆。')
    with st.container():
        a,b,c = st.columns([2,2,2])
        pending = int(rows.status.eq('pending').sum()); errors = int(rows.status.eq('error').sum())
        amount = a.selectbox('本次執行數量',[10,20,50,100,0],index=1,format_func=lambda x:'全部剩餘標的' if x==0 else f'{x} 檔',key='scan_amount')
        retry = b.checkbox('重試失敗標的',help='勾選後只重試已失敗的股票，不重複成功結果')
        c.write(''); run = c.button('開始／繼續掃描',type='primary',disabled=(errors if retry else pending)==0)
    st.caption('建議先掃描 10–20 檔確認環境。全市場逐檔訓練可能耗時很久；中斷後重開相同工作即可續跑。請勿在多個視窗同時執行同一工作。')
    if run:
        bar = st.progress(0.,text='開始掃描…')
        try:
            count = run_batch(path,amount,retry,lambda v,m:bar.progress(v,text=m))
            st.success(f'本批次已處理 {count} 檔，成功與失敗皆已記錄。')
        except Exception as exc:
            st.error(f'批次中斷：{exc}。已完成股票仍保留。')
        finally:
            bar.empty()
        rows = pd.DataFrame(get_rows(path))
    ok = rows[rows.status.eq('ok')].copy()
    failed = rows[rows.status.eq('error')].copy()
    pending = int(rows.status.eq('pending').sum())
    fresh = ok[ok.fresh.eq(True)].copy() if not ok.empty else ok.copy()
    a,b,c,d = st.columns(4)
    a.metric('上市名單',len(rows)); b.metric('成功分析',len(ok)); c.metric('失敗',len(failed)); d.metric('尚未執行',pending)
    st.progress((len(ok)+len(failed))/len(rows),text=f'處理進度 {len(ok)+len(failed)} / {len(rows)}；成功且與市場參考日一致 {len(fresh)} 檔')
    ranking,detail,status = st.tabs(['全市場預測排行','個股圖表','名單與執行紀錄'])
    with ranking:
        if fresh.empty:
            st.info('尚無與市場參考日一致的成功預測；不展示虛構排行。')
        else:
            st.subheader('預測分布（同一參考日）')
            a,b,c = st.columns(3)
            for box,s in zip((a,b,c),('看多','中立','看空')): box.metric(s,int(fresh.signal.eq(s).sum()))
            f = px.histogram(fresh,x='forecast_pct',nbins=35,labels={'forecast_pct':'預測報酬率 (%)'},template='plotly_dark')
            f.update_yaxes(title='股票數'); st.plotly_chart(f,use_container_width=True)
            st.subheader('預測報酬率排行榜')
            a,b,c = st.columns(3)
            industry = a.multiselect('產業',sorted(fresh.industry.unique()))
            sig = b.multiselect('訊號',['看多','中立','看空'],default=['看多','中立','看空'])
            query = c.text_input('搜尋代號／名稱','')
            a,b,c = st.columns(3)
            beats = a.checkbox('僅顯示 RMSE 優於零報酬基準')
            min_active = b.number_input('最少測試有效訊號',min_value=0,value=0,step=10)
            top = c.selectbox('圖表顯示檔數',[10,20,50],index=1)
            view = fresh.copy()
            if industry: view = view[view.industry.isin(industry)]
            view = view[view.signal.isin(sig) & view.active_count.ge(min_active)]
            if beats: view = view[view.beats_zero.eq(True)]
            if query.strip(): view = view[view.code.str.contains(query.strip(),regex=False)|view.name.str.contains(query.strip(),regex=False,case=False)]
            view = view.sort_values(['forecast_pct','code'],ascending=[False,True])
            st.caption(f'符合篩選 {len(view)} / {len(fresh)} 檔；以模型預測百分比排序，不是獲利機率。未掃描及過期資料不列入。')
            if not view.empty:
                chart = view.head(top).copy(); chart['標的'] = chart.code+' '+chart.name
                fig = px.bar(chart.iloc[::-1],x='forecast_pct',y='標的',orientation='h',color='signal',color_discrete_map={'看多':'#ef4444','看空':'#22c55e','中立':'#94a3b8'},labels={'forecast_pct':'預測報酬率 (%)','signal':'研究訊號'},template='plotly_dark',height=max(360,top*25))
                st.plotly_chart(fig,use_container_width=True)
            cols = ['code','name','industry','forecast_pct','signal','close','predicted_close','direction_pct','coverage_pct','active_count','test_count','rmse','zero_rmse','beats_zero','last_date']
            st.dataframe(display(view[cols]).round(3),use_container_width=True,hide_index=True)
            st.download_button('下載目前排行榜 CSV',csv(view[cols]),'listed_ranking.csv','text/csv')
            st.caption('依驗證集選閾值；方向準確率只針對有效訊號，非交易勝率。各股歷史長度不同，測試期間可能不同。')
    with detail:
        if ok.empty: st.info('完成至少一檔訓練即可查看個股圖表。')
        else:
            lookup = ok.set_index('code')
            code = st.selectbox('選擇已完成股票',ok.code.tolist(),format_func=lambda x:x+' '+lookup.loc[x,'name'],key='market_detail_'+name)
            r = lookup.loc[code]
            if not r.fresh: st.warning('該股行情日期不同於市場參考日，已排除於同日排行。')
            a,b,c,d = st.columns(4)
            a.metric('預測報酬率',f'{r.forecast_pct:+.2f}%'); b.metric('推估還原價',f'{r.predicted_close:.2f}')
            c.metric('研究訊號',r.signal); d.metric('RMSE (百分點)',f'{r.rmse:.3f}')
            st.caption(f'行情日期：{r.last_date}｜有效訊號 {r.active_count} / {r.test_count}｜預測值不是即時成交價')
            try:
                d = load_detail(path,code); q=d['quotes']; p=d['predictions']
                for n in (5,20,60): q[f'MA{n}']=q.Close.rolling(n).mean()
                st.plotly_chart(candles(q.tail(120)),use_container_width=True)
                a,b=st.columns(2)
                a.plotly_chart(forecast_chart(p,price=True),use_container_width=True)
                b.plotly_chart(forecast_chart(p),use_container_width=True)
                a,b=st.columns(2)
                a.plotly_chart(loss_chart(d['history']),use_container_width=True)
                b.plotly_chart(signal_chart(p,float(r.threshold_pct)),use_container_width=True)
                st.dataframe(pd.DataFrame({k:v for k,v in d['metrics'].items() if isinstance(v,dict)}).T,use_container_width=True)
                st.download_button('下載個股預測 CSV',p.to_csv().encode('utf-8-sig'),code+'_predictions.csv','text/csv')
            except Exception as exc: st.error(f'個股資料讀取失敗：{exc}')
    with status:
        export = rows.drop(columns=['summary'],errors='ignore').copy()
        export['status'] = export.status.map({'pending':'尚未執行','error':'失敗','ok':'成功'})
        st.dataframe(display(export),hide_index=True,use_container_width=True)
        st.download_button('下載全部股票與執行狀態 CSV',csv(export),'listed_all_status.csv','text/csv')
        if not failed.empty:
            st.warning(f'{len(failed)} 檔失敗。可勾選重試失敗標的；新上市資料不足時仍可能失敗。')
    st.caption('研究限制：以目前上市名單回看歷史存在存活者偏誤；未模擬成交、交易成本、投資組合或資金配置。')

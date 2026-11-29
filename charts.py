"""集中管理 Plotly 圖表，所有百分比以百分點呈現。"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ACTUAL = '#38bdf8'
PRED = '#fbbf24'
UP = '#ef4444'  # 台股慣例：紅漲綠跌
DOWN = '#22c55e'


def layout(fig, ylabel=None, height=380):
    fig.update_layout(template='plotly_dark', height=height, margin=dict(l=12,r=18,t=20,b=15),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', hovermode='x unified')
    fig.update_xaxes(showgrid=False)
    if ylabel:
        fig.update_yaxes(title_text=ylabel)
    return fig


def candles(q):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.035,
                        row_heights=[.76,.24])
    fig.add_trace(go.Candlestick(x=q.index, open=q.Open, high=q.High, low=q.Low, close=q.Close,
        name='還原 K 線', increasing_line_color=UP, decreasing_line_color=DOWN), row=1,col=1)
    for n,color in [(5,'#fbbf24'),(20,'#38bdf8'),(60,'#a78bfa')]:
        values = q[f'MA{n}'] if f'MA{n}' in q else q.Close.rolling(n).mean()
        fig.add_trace(go.Scatter(x=q.index, y=values, mode='lines', name=f'MA{n}', line=dict(color=color,width=1.4)),row=1,col=1)
    fig.add_trace(go.Bar(x=q.index,y=q.Volume,name='成交量', marker_color=np.where(q.Close>=q.Open,UP,DOWN)),row=2,col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text='還原價格',row=1,col=1)
    fig.update_yaxes(title_text='成交量（股）',row=2,col=1)
    return layout(fig,height=520)


def forecast_chart(p, price=False):
    fig=go.Figure()
    a,b,unit,mult = ('ActualClose','PredictedClose','還原價格',1) if price else ('ActualReturn','PredictedReturn','報酬率 (%)',100)
    fig.add_trace(go.Scatter(x=p.index,y=p[a]*mult,name='實際',line=dict(color=ACTUAL,width=1.8)))
    fig.add_trace(go.Scatter(x=p.index,y=p[b]*mult,name='LSTM 預測',line=dict(color=PRED,width=1.7)))
    if not price: fig.add_hline(y=0,line_dash='dot',line_color='#64748b')
    return layout(fig,unit)


def loss_chart(h):
    fig=go.Figure()
    for key,name,color in [('loss','Train loss',ACTUAL),('val_loss','Validation loss',PRED)]:
        fig.add_trace(go.Scatter(x=np.arange(1,len(h)+1),y=h[key],name=name,line=dict(color=color)))
    fig.update_xaxes(title_text='Epoch')
    return layout(fig,'Huber + regularization loss',340)


def scatter_chart(p):
    x=p.ActualReturn*100; y=p.PredictedReturn*100
    lo=min(x.min(),y.min()); hi=max(x.max(),y.max())
    fig=go.Figure(go.Scatter(x=x,y=y,mode='markers',name='測試樣本',marker=dict(color=ACTUAL,opacity=.6,size=6)))
    fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='理想預測',line=dict(color='#94a3b8',dash='dash')))
    fig.update_xaxes(title_text='實際報酬率 (%)'); fig.update_yaxes(scaleanchor='x',scaleratio=1)
    return layout(fig,'預測報酬率 (%)',360)


def signal_chart(p, threshold):
    fig=go.Figure(go.Scatter(x=p.index,y=p.PredictedReturn*100,name='預測報酬率',line=dict(color=PRED)))
    for s,name,color,symbol in [(1,'看多',UP,'triangle-up'),(-1,'看空',DOWN,'triangle-down')]:
        z=p[p.Signal==s]
        fig.add_trace(go.Scatter(x=z.index,y=z.PredictedReturn*100,mode='markers',name=name,marker=dict(color=color,symbol=symbol,size=9)))
    for level in sorted({-threshold,threshold}):
        fig.add_hline(y=level,line_dash='dash',line_color='#94a3b8')
    return layout(fig,'預測報酬率 (%)',350)

"""離線單元測試；不下載股票、不訓練 TensorFlow。"""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from market_engine import parse_isin, create_run, get_rows, run_batch, load_detail, pending_codes
from charts import candles, forecast_chart, loss_chart, signal_chart


def fake_result(symbol, last='2026-11-27'):
    idx=pd.date_range('2026-11-25', periods=3)
    pred=pd.DataFrame({'ActualReturn':[.01,-.02,.03],'PredictedReturn':[.02,-.01,.01], 'ActualClose':[100,98,101],'PredictedClose':[101,99,99],'Signal':[1,-1,1]},index=idx)
    quotes=pd.DataFrame({'Open':[99,100,98],'High':[101,101,102],'Low':[98,97,97],'Close':[100,98,101],'Volume':[1000,2000,1500]},index=idx)
    m={'RMSE_pct_points':1.2,'active_direction_pct':100.,'coverage_pct':100.,'active_count':3}
    return {'forecast':.02,'last_close':101.,'last_date':last,'metrics':{'threshold_pct':.5,'LSTM':m,'ZeroReturn':{'RMSE_pct_points':2.}},'predictions':pred,'quotes':quotes,'history':pd.DataFrame({'loss':[.9,.8],'val_loss':[1.,.9]})}


class MarketTests(unittest.TestCase):
    def test_universe(self):
        def row(code,name,market,cfi): return '<tr>'+''.join(f'<td>{v}</td>' for v in [code+'　'+name,'ISIN','2020/01/01',market,'半導體',cfi,''])+'</tr>'
        html='<table>'+row('2330','台積電','上市','ESVUFR')+row('0050','ETF','上市','CEOGEU')+row('2330A','特別股','上市','EPVUFR')+row('6488','環球晶','上櫃','ESVUFR')+row('9105','TDR','上市','EDXXXX')+row('1256','鮮活果汁-KY','TWSE LISTED','ESVUFR')+'</table>'
        self.assertEqual([r['code'] for r in parse_isin(html)],['1256','2330'])
    def test_persistence_retry_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=[dict(code=c,name=c,industry='測試',listed='2020/01/01') for c in ['1101','1102','2330']]
            p=create_run(Path(tmp),rows,'fixture',dict(start='2019-01-01',end='2026-11-29',reference='2026-11-27',lags=30,epochs=5,batch_size=64,pause=0))
            def trainer(symbol,*args,**kwargs):
                self.assertEqual(kwargs['end'],'2026-11-29')
                if symbol=='1102.TW': raise ValueError('測試錯誤')
                return fake_result(symbol,'2026-11-26' if symbol=='2330.TW' else '2026-11-27')
            self.assertEqual(run_batch(p,1,trainer=trainer),1)
            self.assertEqual(pending_codes(p),['1102','2330'])
            self.assertEqual(run_batch(p,0,trainer=trainer),2)
            r=get_rows(p); self.assertEqual([i['status'] for i in r],['ok','error','ok']); self.assertTrue(r[0]['fresh']); self.assertFalse(r[2]['fresh'])
            self.assertEqual(pending_codes(p,True),['1102'])
            run_batch(p,0,retry=True,trainer=lambda *a,**k:fake_result('1102'))
            self.assertEqual([i['status'] for i in get_rows(p)],['ok','ok','ok'])
            d=load_detail(p,'1101'); self.assertEqual(len(d['predictions']),3)
            for fig in [candles(d['quotes']),forecast_chart(d['predictions']),loss_chart(d['history']),signal_chart(d['predictions'],.5)]: self.assertTrue(fig.to_json())

if __name__=='__main__': unittest.main()

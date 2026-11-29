"""上市普通股名單、可續跑的掃描工作與本機 SQLite 結果。"""
import json
import math
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import pandas as pd
from io import StringIO

ISIN_URL = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=2'
EN_URL = 'https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2'
COMPANY_URL = 'https://openapi.twse.com.tw/v1/opendata/t187ap03_L'


def parse_isin(html):
    """只接受上市、4 位股票代號及 CFI ES（普通股）。不靠代號猜證券類型。"""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    rows = {}
    for tr in soup.find_all('tr'):
        cells = [td.get_text(' ', strip=True) for td in tr.find_all('td', recursive=False)]
        if len(cells) < 6 or cells[3] not in ('上市', 'TWSE LISTED') or not re.fullmatch(r'ES[A-Z]{4}', cells[5]):
            continue
        m = re.fullmatch(r'(\d{4})\s+(.+)', cells[0])
        if m:
            code, name = m.groups()
            rows[code] = {'code': code, 'name': name, 'industry': cells[4], 'listed': cells[2]}
    return sorted(rows.values(), key=lambda r: r['code'])


def fetch_universe():
    import requests
    errors = []
    for url in (ISIN_URL, EN_URL):
        try:
            response = requests.get(url, timeout=60, headers={'User-Agent':'Mozilla/5.0'})
            response.raise_for_status()
            html = response.content.decode('cp950', errors='replace') if url == ISIN_URL else response.text
            rows = parse_isin(html)
            if len(rows) < 500:
                raise ValueError(f'名單僅 {len(rows)} 筆，拒絕使用疑似不完整的名單')
            # 中文來源若失敗，可用英文 ISIN 名單，再嘗試補中文簡稱。
            if url == EN_URL:
                try:
                    res = requests.get(COMPANY_URL, timeout=30); res.raise_for_status()
                    names = {str(x['公司代號']): x.get('公司簡稱') or x.get('公司名稱') for x in res.json()}
                    for r in rows:
                        r['name'] = names.get(r['code']) or r['name']
                except Exception:
                    pass
            return rows, url
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError('證交所名單取得失敗：' + '；'.join(errors))


def market_reference(end):
    # 截止日為排除當日的固定日；用加權指數判斷最近可用市場日期。
    from taiwan_lstm_v2 import fetch_stock
    start = str((pd.Timestamp(end) - pd.Timedelta(days=30)).date())
    q = fetch_stock('^TWII', start, end=end)
    if q.empty:
        raise ValueError('無法取得加權指數最近交易日，請稍後重試')
    return str(q.index[-1].date())


@contextmanager
def db(path):
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def create_run(root, rows, source, config):
    root.mkdir(parents=True, exist_ok=True)
    path = root / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6] + '.sqlite')
    with db(path) as c:
        c.execute('CREATE TABLE meta (value TEXT NOT NULL)')
        c.execute('CREATE TABLE stocks (code TEXT PRIMARY KEY, name TEXT, industry TEXT, listed TEXT, status TEXT NOT NULL, summary TEXT, detail TEXT, error TEXT)')
        c.execute('INSERT INTO meta VALUES (?)', (json.dumps({**config, 'source':source, 'universe_count':len(rows)}, ensure_ascii=False),))
        c.executemany('INSERT INTO stocks(code,name,industry,listed,status) VALUES (?,?,?,?,?)', [(r['code'],r['name'],r['industry'],r['listed'],'pending') for r in rows])
    return path


def get_meta(path):
    with db(path) as c:
        return json.loads(c.execute('SELECT value FROM meta').fetchone()[0])


def get_rows(path):
    with db(path) as c:
        data = c.execute('SELECT code,name,industry,listed,status,summary,error FROM stocks ORDER BY code').fetchall()
    return [{**dict(r), **(json.loads(r['summary']) if r['summary'] else {})} for r in data]


def summarize(result, reference):
    forecast = float(result['forecast']) * 100
    close = float(result['last_close'])
    m = result['metrics']['LSTM']; zero = result['metrics']['ZeroReturn']
    t = float(result['metrics']['threshold_pct'])
    if not all(math.isfinite(x) for x in (forecast, close, t, m['RMSE_pct_points'], zero['RMSE_pct_points'])) or close <= 0:
        raise ValueError('模型結果包含無效數值')
    return {'forecast_pct':forecast,'close':close,'predicted_close':close*(1+forecast/100),
            'signal':'看多' if forecast > t else '看空' if forecast < -t else '中立',
            'threshold_pct':t,'direction_pct':m['active_direction_pct'],'coverage_pct':m['coverage_pct'],
            'active_count':m['active_count'],'test_count':len(result['predictions']),
            'rmse':m['RMSE_pct_points'],'zero_rmse':zero['RMSE_pct_points'],
            'beats_zero':m['RMSE_pct_points'] < zero['RMSE_pct_points'],
            'last_date':result['last_date'],'fresh':result['last_date']==reference}


def save_success(path, code, result, reference):
    summary = summarize(result, reference)
    # 只存圖表所需數據與指標，不保留所有模型於 RAM、不反序列化 pickle。
    keys = ('predictions','history','quotes')
    detail = {k: result[k].to_json(orient='split', date_format='iso', double_precision=15) for k in keys}
    detail['metrics'] = result['metrics']
    with db(path) as c:
        c.execute("UPDATE stocks SET status='ok', summary=?,detail=?,error=NULL WHERE code=?", (json.dumps(summary,ensure_ascii=False,allow_nan=False),json.dumps(detail,ensure_ascii=False,allow_nan=False),code))


def save_error(path, code, error):
    with db(path) as c:
        c.execute("UPDATE stocks SET status='error',error=?,summary=NULL,detail=NULL WHERE code=?", (str(error)[:1000],code))


def load_detail(path, code):
    with db(path) as c:
        row = c.execute("SELECT detail FROM stocks WHERE code=? AND status='ok'",(code,)).fetchone()
    if row is None:
        raise ValueError('此股票尚無成功結果')
    d = json.loads(row[0])
    for key in ('predictions','history','quotes'):
        d[key] = pd.read_json(StringIO(d[key]),orient='split')
        if key != 'history':
            d[key].index = pd.to_datetime(d[key].index)
    return d


def pending_codes(path, retry=False):
    with db(path) as c:
        status = 'error' if retry else 'pending'
        return [r[0] for r in c.execute('SELECT code FROM stocks WHERE status=? ORDER BY code',(status,))]


def run_batch(path, limit, retry=False, on_progress=None, trainer=None):
    import gc
    import time
    if trainer is None:
        from dashboard_engine import train as trainer
    meta = get_meta(path)
    codes = pending_codes(path,retry)
    if limit > 0: codes = codes[:limit]
    for i, code in enumerate(codes):
        def progress(value, message):
            if on_progress: on_progress((i+max(0,min(1,float(value))))/len(codes), f'{i+1}/{len(codes)} {code} | {message}')
        try:
            result = trainer(code+'.TW',meta['start'],meta['lags'],meta['epochs'],meta['batch_size'],progress,end=meta['end'])
            save_success(path,code,result,meta['reference'])
            del result
        except Exception as exc:
            save_error(path,code,exc)
        finally:
            gc.collect()
        progress(1,'本檔已記錄')
        if i+1 < len(codes): time.sleep(meta.get('pause',1.0))
    return len(codes)

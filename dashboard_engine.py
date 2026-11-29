"""連接原本 V2 模型與網頁；不在測試集上調整任何參數。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from taiwan_lstm_v2 import (FEATURES, fetch_stock, prepare_features, make_dataset,
                            build_model, choose_threshold, signals, metrics)


def train(symbol, start, lags, epochs, batch_size, progress=None, end=None):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    if progress:
        progress(0.02, '下載歷史行情…')
    quotes = fetch_stock(symbol, start, end=end)
    d = prepare_features(quotes)
    x, y, a, b, sx, sy = make_dataset(d, lags)
    model = build_model(lags)

    # 每個 epoch 更新網頁，不用測試資料做 early stopping。
    class WebProgress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progress:
                loss = (logs or {}).get('val_loss', float('nan'))
                progress(min(.90, .05 + .85 * (epoch+1)/epochs),
                         f'Epoch {epoch+1}/{epochs} | val_loss={loss:.5f}')

    history = model.fit(x[:a], y[:a], validation_data=(x[a:b], y[a:b]),
        epochs=epochs, batch_size=batch_size, shuffle=False, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12,
                    restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5,
                    patience=5, min_lr=1e-5), WebProgress()])
    if progress:
        progress(.93, '評估樣本外預測…')
    def predict(z):
        return sy.inverse_transform(model.predict(z, verbose=0)).ravel()
    actual = d.Return.to_numpy()[lags:]
    threshold = choose_threshold(actual[a:b], predict(x[a:b]))
    pred = predict(x[b:])
    previous = d.Return.to_numpy()[lags+b-1:-1]
    close = d.Close.to_numpy()
    frame = pd.DataFrame({'ActualReturn': actual[b:], 'PredictedReturn': pred,
        'ActualClose': close[lags+b:], 'PredictedClose': close[lags+b-1:-1]*(1+pred),
        'Signal': signals(pred, threshold)}, index=d.index[lags+b:])
    frame.index.name = 'Date'
    latest = sx.transform(d[FEATURES].iloc[-lags:].to_numpy()).astype('float32')[None, :, :]
    forecast = float(predict(latest)[0])
    report = {'threshold_pct': threshold*100,
              'LSTM': metrics(actual[b:], pred, threshold),
              'ZeroReturn': metrics(actual[b:], np.zeros_like(pred), threshold),
              'PreviousReturn': metrics(actual[b:], previous, threshold)}
    result = {'predictions': frame, 'history': pd.DataFrame(history.history), 'metrics': report,
              'quotes': quotes, 'features': d, 'symbol': symbol,
              'forecast': forecast, 'last_close': float(close[-1]), 'last_date': str(d.index[-1].date()),
              'splits': {name: {'samples': hi-lo, 'start': str(d.index[lags+lo].date()),
                               'end': str(d.index[lags+hi-1].date())}
                         for name, lo, hi in [('Train',0,a),('Validation',a,b),('Test',b,len(x))]},
              'params': {'start': str(start), 'lags': lags, 'epochs': epochs, 'batch_size': batch_size},
              'device': ', '.join(v.name for v in tf.config.list_physical_devices('GPU')) or 'CPU'}
    if progress:
        progress(1.0, '訓練與評估完成')
    return result


def load_results(directory):
    """讀取 V2 CLI 輸出的 CSV/JSON；不執行不可信的 pickle 或模型。"""
    path = Path(directory).expanduser()
    frame = pd.read_csv(path/'predictions.csv', parse_dates=['Date']).set_index('Date').sort_index()
    required = ['ActualReturn', 'PredictedReturn', 'ActualClose', 'PredictedClose', 'Signal']
    if frame.empty or frame.index.hasnans or frame.index.has_duplicates or not set(required).issubset(frame.columns):
        raise ValueError('predictions.csv 缺少必要欄位、日期無效或重複。')
    frame[required] = frame[required].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(frame[required].to_numpy()).all() or not frame.Signal.isin([-1,0,1]).all():
        raise ValueError('預測資料有非有限數值或無效訊號。')
    report = json.loads((path/'metrics.json').read_text(encoding='utf-8'))
    threshold = float(report['threshold_pct'])/100
    if not np.isfinite(threshold) or threshold < 0 or not np.array_equal(signals(frame.PredictedReturn, threshold), frame.Signal):
        raise ValueError('CSV 訊號與 metrics.json 閾值不一致。請確認檔案來自同一次訓練。')
    actual_report = metrics(frame.ActualReturn, frame.PredictedReturn, threshold)
    for key in ('RMSE_pct_points','MAE_pct_points','coverage_pct','active_count'):
        if not np.isclose(actual_report[key], report['LSTM'][key]):
            raise ValueError('CSV 與 JSON 績效不一致。請確認檔案來自同一次訓練。')
    history = pd.read_csv(path/'training_history.csv')
    if history.empty or not {'loss','val_loss'}.issubset(history.columns):
        raise ValueError('training_history.csv 缺少 loss 或 val_loss。')
    return {'predictions': frame, 'history': history, 'metrics': report,
            'quotes': None, 'features': None, 'symbol': None, 'forecast': None,
            'last_date': str(frame.index[-1].date()), 'last_close': None,
            'splits': None, 'params': None, 'device': None}

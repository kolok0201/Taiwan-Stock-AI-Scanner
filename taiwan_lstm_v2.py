"""台股 LSTM V2：收盤後預測下一交易日的還原價格報酬率。"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

FEATURES = ['Return', 'LogReturn', 'RSI_5', 'RSI_14', 'MA5_gap',
            'MA10_gap', 'MA20_gap', 'MA60_gap', 'MACD', 'MACD_signal',
            'VolumeRatio20', 'Volatility20', 'ATR14', 'ROC10', 'BB_position']


def fetch_stock(symbol, start, end=None):
    import yfinance as yf
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False, timeout=25)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise ValueError(f'{symbol} 無資料，請檢查代號或網路。')
    df = df.sort_index().loc[~df.index.duplicated(keep='last')]
    # 保守排除台北當日行情，避免未收盤資料；當天收盤後亦排除。
    today = pd.Timestamp.now(tz='Asia/Taipei').date()
    df = df[df.index.date < today]
    return df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])


def rsi(close, period):
    change = close.diff()
    gain = change.clip(lower=0).rolling(period).mean()
    loss = (-change.clip(upper=0)).rolling(period).mean()
    # 兩者皆為零（無價格變化）時，RSI 設為中性 50。
    ratio = gain / loss.replace(0, np.nan)
    value = 100 - 100 / (1 + ratio)
    value = value.mask((loss == 0) & (gain > 0), 100)
    return value.mask((gain == 0) & (loss == 0), 50)


def prepare_features(df):
    c = df['Close'].astype(float)
    v = df['Volume'].astype(float)
    d = pd.DataFrame(index=df.index)
    d['Close'] = c
    d['Return'] = c.pct_change(fill_method=None)  # 0.01 代表 1%
    d['LogReturn'] = np.log(c / c.shift(1))
    for p in [5, 14]:
        d[f'RSI_{p}'] = rsi(c, p)
    for p in [5, 10, 20, 60]:
        d[f'MA{p}_gap'] = c / c.rolling(p).mean() - 1
    macd = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    d['MACD'] = macd / c
    d['MACD_signal'] = macd.ewm(span=9, adjust=False, min_periods=9).mean() / c
    d['VolumeRatio20'] = v / v.rolling(20).mean().replace(0, np.nan)
    d['Volatility20'] = d['Return'].rolling(20).std()
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - c.shift()).abs(), (df['Low'] - c.shift()).abs()], axis=1).max(axis=1)
    d['ATR14'] = tr.rolling(14).mean() / c
    d['ROC10'] = c.pct_change(10, fill_method=None)
    ma = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d['BB_position'] = ((c - ma) / (2 * sd.replace(0, np.nan))).mask(sd == 0, 0)
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    return d


def make_dataset(d, lags=30):
    raw = d[FEATURES].to_numpy(dtype=float)
    target = d['Return'].to_numpy(dtype=float)
    n = len(d) - lags
    if n < 200:
        raise ValueError('有效樣本不足 200 筆，請增加歷史資料。')
    a, b = int(n * .70), int(n * .85)
    # 訓練最後一筆輸入位置為 lags+a-2；僅用訓練輸入擬合 X scaler。
    sx = StandardScaler().fit(raw[:lags + a - 1])
    # Y scaler 僅以訓練標籤擬合。
    sy = StandardScaler().fit(target[lags:lags+a, None])
    scaled = sx.transform(raw)
    x = np.stack([scaled[i:i+lags] for i in range(n)]).astype('float32')
    y = sy.transform(target[lags:, None]).astype('float32')
    return x, y, a, b, sx, sy


def signals(pred, threshold):
    pred = np.asarray(pred).ravel()
    return np.where(pred > threshold, 1, np.where(pred < -threshold, -1, 0))


def metrics(actual, pred, threshold):
    actual, pred = np.asarray(actual).ravel(), np.asarray(pred).ravel()
    s = signals(pred, threshold)
    active = s != 0
    up, down = int((s == 1).sum()), int((s == -1).sum())
    return {'RMSE_pct_points': float(np.sqrt(mean_squared_error(actual, pred))*100),
            'MAE_pct_points': float(mean_absolute_error(actual, pred)*100),
            'all_direction_pct': float((np.sign(actual) == np.sign(pred)).mean()*100),
            'active_direction_pct': float((np.sign(actual[active]) == s[active]).mean()*100) if active.any() else None,
            'coverage_pct': float(active.mean()*100), 'active_count': int(active.sum()),
            'up_signals': up, 'down_signals': down,
            'bias_ratio': up/down if down else None}


def choose_threshold(actual, pred):
    # 只用驗證集；至少 20 筆且覆蓋率至少 20%，避免只挑少數訊號。
    actual, pred = np.asarray(actual).ravel(), np.asarray(pred).ravel()
    minimum = max(20, int(np.ceil(len(actual)*.2)))
    candidates = []
    for t in [0, .001, .002, .003, .005, .0075, .01, .015, .02]:
        m = metrics(actual, pred, t)
        if m['active_count'] >= minimum:
            candidates.append((m['active_direction_pct'], m['coverage_pct'], -t))
    return -max(candidates)[2] if candidates else 0.0


def build_model(lags):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    model = tf.keras.Sequential([
        layers.Input(shape=(lags, len(FEATURES))),
        layers.LSTM(64, kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(.2),
        layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(.1),
        layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001, clipnorm=1.0),
                  loss=tf.keras.losses.Huber(delta=1.0), metrics=['mae'])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--symbol', default='2330.TW')
    parser.add_argument('--start', default='2019-01-01')
    parser.add_argument('--lags', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--output', default='lstm_results')
    args = parser.parse_args()
    if args.lags < 1 or args.epochs < 1:
        parser.error('lags 與 epochs 必須為正整數')
    import tensorflow as tf
    import joblib
    import matplotlib.pyplot as plt
    tf.keras.utils.set_random_seed(42)
    print('GPU:', tf.config.list_physical_devices('GPU'))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    d = prepare_features(fetch_stock(args.symbol, args.start))
    x, y, a, b, sx, sy = make_dataset(d, args.lags)
    dates = d.index[args.lags:]
    for name, lo, hi in [('Train', 0, a), ('Validation', a, b), ('Test', b, len(x))]:
        print(f'{name}: {x[lo:hi].shape}, {dates[lo].date()} ~ {dates[hi-1].date()}')
    model = build_model(args.lags)
    model.summary()
    history = model.fit(x[:a], y[:a], validation_data=(x[a:b], y[a:b]),
                        epochs=args.epochs, batch_size=32, shuffle=False, verbose=1,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
                                   tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=5, min_lr=1e-5)])
    def predict(z):
        return sy.inverse_transform(model.predict(z, verbose=0)).ravel()
    actual = d['Return'].to_numpy()[args.lags:]
    threshold = choose_threshold(actual[a:b], predict(x[a:b]))
    test_pred = predict(x[b:])
    test_actual = actual[b:]
    prev = d['Return'].to_numpy()[args.lags+b-1:-1]
    # 兩種基準模型均使用相同測試期間；閾值亦相同以便對照。
    report = {'threshold_pct': threshold*100,
              'LSTM': metrics(test_actual, test_pred, threshold),
              'ZeroReturn': metrics(test_actual, np.zeros_like(test_actual), threshold),
              'PreviousReturn': metrics(test_actual, prev, threshold)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    last = sx.transform(d[FEATURES].iloc[-args.lags:].to_numpy()).astype('float32')[None, :, :]
    forecast = float(predict(last)[0])
    close = float(d['Close'].iloc[-1])
    direction = {1:'看多', -1:'看空', 0:'中立'}[int(signals([forecast], threshold)[0])]
    print(f'最後資料日: {d.index[-1].date()} | 還原收盤價: {close:.2f}')
    print(f'次一交易日預測: {forecast:+.3%} | 推估還原收盤價: {close*(1+forecast):.2f} | 研究訊號: {direction}')
    previous_close = d['Close'].to_numpy()[args.lags+b-1:-1]
    frame = pd.DataFrame({'ActualReturn': test_actual, 'PredictedReturn': test_pred,
                          'ActualClose': d['Close'].to_numpy()[args.lags+b:],
                          'PredictedClose': previous_close*(1+test_pred),
                          'Signal': signals(test_pred, threshold)}, index=dates[b:])
    frame.index.name = 'Date'
    frame.to_csv(out/'predictions.csv', encoding='utf-8-sig')
    pd.DataFrame(history.history).to_csv(out/'training_history.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    model.save(out/'model.keras')
    joblib.dump({'feature_scaler':sx, 'target_scaler':sy, 'features':FEATURES,
                 'lags':args.lags, 'symbol':args.symbol, 'threshold':threshold}, out/'preprocessing.joblib')
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(history.history['loss'], label='Train loss')
    ax.plot(history.history['val_loss'], label='Validation loss')
    ax.set(xlabel='Epoch', ylabel='Loss', title='Training history'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'loss.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frame.index, frame.ActualReturn*100, label='Actual return', alpha=.7)
    ax.plot(frame.index, frame.PredictedReturn*100, label='Predicted return')
    ax.axhline(0, linewidth=.7); ax.set(ylabel='Return (%)', title=f'{args.symbol}: out-of-sample forecast'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'forecast.png', dpi=150); plt.close(fig)
    print('輸出資料夾:', out.resolve())


if __name__ == '__main__':
    main()

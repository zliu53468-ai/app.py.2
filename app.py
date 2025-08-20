# 在文件頂部導入新庫，替換原有的 SimpleBaccaratModel 類
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

class ML_BaccaratModel:  # 錯誤1: 缺少冒號(:)
    def __init__(self, window_size=5):  # 錯誤2: 缺少冒號(:)
        self.window_size = window_size
        self.history = []
        self.model = XGBClassifier(n_estimators=100, random_state=42)
        self.le = LabelEncoder()
        self.is_trained = False
        # 擬合 LabelEncoder
        self.le.fit(["庄", "闲", "和"])  # 錯誤3: 字串必須加引號("")

    def _create_features(self, data):  # 錯誤4: 缺少冒號(:)
        """將歷史數據轉為特徵向量"""
        X, y = [], []
        for i in range(len(data) - self.window_size):
            # 取窗口內的數據作為特徵
            features = data[i:i+self.window_size]  # 錯誤5: 切片錯誤 ii+ 應為 i:
            # 下一個結果作為標籤
            label = data[i+self.window_size]
            X.append(features)
            y.append(label)
        return np.array(X), np.array(y)

    def fit(self, new_history):  # 錯誤6: 缺少冒號(:)
        # 轉換文字為數字
        numeric_history = self.le.transform(new_history).tolist()
        self.history.extend(numeric_history)
        
        if len(self.history) > self.window_size * 2:  # 錯誤7: 缺少冒號(:) 和比較運算符 >
            X, y = self._create_features(self.history)
            self.model.fit(X, y)
            self.is_trained = True

    def predict(self):  # 錯誤8: 缺少冒號(:)
        if not self.is_trained or len(self.history) < self.window_size:  # 錯誤9: 比較運算符 <
            # fallback to simple statistics
            counts = np.bincount(self.history)
            prediction_num = np.argmax(counts) if counts.sum() > 0 else 0  # 錯誤10: 比較運算符 >
            confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5  # 錯誤11: 除號 / 和比較 >
            return self.le.inverse_transform([prediction_num])[0], float(confidence)
        
        # 取最近 window_size 個數據作為特徵
        recent_features = np.array(self.history[-self.window_size:]).reshape(1, -1)  # 錯誤12: 切片缺少冒號 :
        prediction_num = self.model.predict(recent_features)[0]
        # 取得預測概率
        proba = self.model.predict_proba(recent_features)[0]
        confidence = float(proba[prediction_num])
        
        return self.le.inverse_transform([prediction_num])[0], confidence
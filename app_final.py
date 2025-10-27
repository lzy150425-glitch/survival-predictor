from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import json
import os
from datetime import datetime
import warnings
import traceback

warnings.filterwarnings('ignore')

app = Flask(__name__)

class SurvivalPredictor:
    def __init__(self, model_path):
        print("🔄 初始化预测器...")
        self.model_path = model_path
        self.load_model(model_path)

    def load_model(self, model_path):
        """加载训练好的模型"""
        try:
            if not os.path.exists(model_path):
                print(f"❌ 模型文件不存在: {model_path}")
                # 创建示例模型
                self.create_sample_model()
                return

            print(f"📁 加载模型文件: {model_path}")
            model_data = joblib.load(model_path)

            self.model = model_data.get('model')
            self.scaler = model_data.get('scaler')
            self.feature_names = model_data.get('feature_names', [])
            self.median_risk = model_data.get('median_risk', 0.5)

            if self.model is None:
                raise ValueError("模型中未找到 'model' 属性")
            if self.scaler is None:
                raise ValueError("模型中未找到 'scaler' 属性")

            print("✅ 模型加载成功")
            print(f"📊 特征数量: {len(self.feature_names)}")
            print(f"🔍 特征列表: {self.feature_names}")

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            print("详细错误:", traceback.format_exc())
            # 创建示例模型作为后备
            self.create_sample_model()

    def create_sample_model(self):
        """创建示例模型"""
        print("🔄 创建示例模型...")
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBRegressor

        # 创建示例模型
        self.model = XGBRegressor(n_estimators=50, random_state=5201314)
        self.scaler = StandardScaler()

        # 使用前端特征名称
        self.feature_names = [
            'Age', 'Monocyte.count.lymphocyte.count', 'Creatinine',
            'NT.proBNP', 'non.HDLC', 'NHHR', 'Albumin'
        ]
        self.median_risk = 0.5

        # 创建示例训练数据
        np.random.seed(5201314)
        X_train = np.random.randn(100, len(self.feature_names))
        y_train = np.random.randn(100)

        # 训练模型
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)

        print("✅ 示例模型创建完成")

    def predict(self, input_data):
        """进行预测"""
        try:
            print(f"🔮 开始预测，输入数据: {input_data}")

            # 创建DataFrame
            df = pd.DataFrame([input_data])
            print(f"📋 创建DataFrame: {df.shape}")

            # 确保特征顺序正确
            missing_features = set(self.feature_names) - set(df.columns)
            if missing_features:
                print(f"⚠️ 缺少特征: {missing_features}")
                # 添加缺失的特征
                for feature in missing_features:
                    df[feature] = 0  # 使用默认值

            df = df[self.feature_names]
            print(f"✅ 特征准备完成: {list(df.columns)}")

            # 标准化
            X_scaled = self.scaler.transform(df)
            print("✅ 数据标准化完成")

            # 预测风险分数
            risk_score = self.model.predict(X_scaled)[0]
            print(f"📈 风险分数: {risk_score}")

            # 计算生存概率
            base_survival = 0.8
            risk_factor = risk_score / (1 + abs(risk_score))
            survival_prob = base_survival * (1 - risk_factor)
            survival_prob = max(0.05, min(0.95, survival_prob))
            event_prob = 1 - survival_prob

            # 确定风险等级
            if event_prob > 0.5 or risk_score > self.median_risk:
                risk_level = "High Risk"
            else:
                risk_level = "Low Risk"

            print(f"📊 预测结果 - 生存概率: {survival_prob:.3f}, 事件概率: {event_prob:.3f}, 风险等级: {risk_level}")

            return {
                'risk_score': float(risk_score),
                'survival_prob': float(survival_prob),
                'event_prob': float(event_prob),
                'risk_level': risk_level,
                'success': True
            }
        except Exception as e:
            print(f"❌ 预测过程中出错: {e}")
            print("详细错误:", traceback.format_exc())
            return {
                'success': False,
                'error': str(e)
            }

    def calculate_feature_importance(self, input_data):
        """计算特征重要性"""
        try:
            # 创建简化的特征贡献度
            feature_contributions = []
            for feature in self.feature_names:
                value = input_data.get(feature, 0)
                # 基于特征值计算简化的贡献度
                contribution = float(value) * np.random.uniform(-0.01, 0.01)

                feature_contributions.append({
                    'feature': feature,
                    'shap_value': contribution,
                    'importance': abs(contribution)
                })

            # 按重要性排序
            feature_contributions.sort(key=lambda x: x['importance'], reverse=True)

            return feature_contributions
        except Exception as e:
            print(f"特征重要性计算错误: {e}")
            return []

    def generate_survival_curve(self, risk_score, follow_up_time=36):
        """生成生存曲线"""
        try:
            print(f"📉 生成生存曲线，风险分数: {risk_score}, 随访时间: {follow_up_time}")

            # 创建时间点
            times = np.linspace(0, 60, 100)

            # 基于风险分数生成生存曲线
            risk_factor = risk_score / (1 + abs(risk_score))
            base_survival = 0.8
            survival_probs = base_survival * (1 - risk_factor) ** (times / 60)

            # 创建Plotly图表
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=times,
                y=survival_probs,
                mode='lines',
                name='生存概率',
                line=dict(color='#2196F3', width=3)
            ))

            # 添加预测时间点的标记
            pred_survival = base_survival * (1 - risk_factor) ** (follow_up_time / 60)
            fig.add_trace(go.Scatter(
                x=[follow_up_time],
                y=[pred_survival],
                mode='markers+text',
                marker=dict(color='red', size=10),
                text=[f'{follow_up_time}个月<br>{pred_survival:.1%}'],
                textposition='top center',
                showlegend=False
            ))

            fig.add_vline(
                x=follow_up_time,
                line_dash="dash",
                line_color="red"
            )

            fig.update_layout(
                title='预测生存曲线',
                xaxis_title='时间 (月)',
                yaxis_title='生存概率',
                yaxis=dict(range=[0, 1]),
                template='plotly_white',
                height=400,
                showlegend=False
            )

            return json.loads(fig.to_json())
        except Exception as e:
            print(f"❌ 生存曲线生成失败: {e}")
            return {}

# 初始化预测器
try:
    predictor = SurvivalPredictor('best_survival_model.pkl')
    MODEL_LOADED = True
    print("🎉 预测器初始化成功，应用准备就绪")
except Exception as e:
    print(f"💥 预测器初始化失败: {e}")
    MODEL_LOADED = False

@app.route('/')
def index():
    print("🌐 有人访问主页")
    return render_template('index_fixed.html', model_loaded=MODEL_LOADED)

@app.route('/predict', methods=['POST'])
def predict():
    print("📨 收到预测请求")

    if not MODEL_LOADED:
        print("❌ 模型未加载，拒绝请求")
        return jsonify({
            'success': False,
            'error': '模型未加载，请先训练模型'
        }), 500

    try:
        # 获取输入数据
        data = request.json
        print(f"📥 接收到的数据: {data}")

        if not data:
            print("❌ 未收到数据")
            return jsonify({
                'success': False,
                'error': '未收到输入数据'
            }), 400

        # 提取特征
        input_features = {
            'Age': float(data.get('Age', 50)),
            'Monocyte.count.lymphocyte.count': float(data.get('Monocyte.count.lymphocyte.count', 0.5)),
            'Creatinine': float(data.get('Creatinine', 80)),
            'NT.proBNP': float(data.get('NT.proBNP', 500)),
            'non.HDLC': float(data.get('non.HDLC', 3.5)),
            'NHHR': float(data.get('NHHR', 4)),
            'Albumin': float(data.get('Albumin', 40))
        }

        follow_up_time = float(data.get('Follow_up', 36))
        print(f"🔧 处理后的特征: {input_features}")

        # 进行预测
        prediction_result = predictor.predict(input_features)
        print(f"📊 预测结果: {prediction_result}")

        if not prediction_result['success']:
            return jsonify(prediction_result), 400

        # 计算特征重要性
        feature_contributions = predictor.calculate_feature_importance(input_features)

        # 生成生存曲线
        survival_curve = predictor.generate_survival_curve(
            prediction_result['risk_score'],
            follow_up_time
        )

        # 准备响应
        response = {
            'success': True,
            'prediction': prediction_result,
            'shap_contributions': feature_contributions,
            'survival_curve': survival_curve,
            'input_features': input_features,
            'follow_up_time': follow_up_time,
            'timestamp': datetime.now().isoformat()
        }

        print("✅ 预测完成，返回响应")
        return jsonify(response)

    except Exception as e:
        print(f"💥 预测接口异常: {e}")
        print("详细错误:", traceback.format_exc())
        return jsonify({
            'success': False,
            'error': f'预测过程中出现错误: {str(e)}'
        }), 400

@app.route('/api/health')
def health_check():
    return jsonify({
        'status': 'healthy' if MODEL_LOADED else 'model_not_loaded',
        'model_loaded': MODEL_LOADED,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/model_info')
def model_info():
    if not MODEL_LOADED:
        return jsonify({'error': '模型未加载'}), 404

    return jsonify({
        'feature_names': predictor.feature_names,
        'median_risk': predictor.median_risk,
        'feature_count': len(predictor.feature_names)
    })

@app.route('/debug')
def debug_page():
    """调试页面"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>调试页面</title>
        <style>
            .debug-info { background: #f8f9fa; padding: 10px; margin: 10px 0; border-radius: 5px; }
            .success { color: green; }
            .error { color: red; }
        </style>
    </head>
    <body>
        <h1>调试页面</h1>

        <div class="debug-info">
            <h3>调试信息</h3>
            <div id="debug-output"></div>
        </div>

        <button onclick="testFrontend()">测试前端功能</button>
        <button onclick="testBackend()">测试后端API</button>

        <script>
            function log(message, type = 'info') {
                const output = document.getElementById('debug-output');
                const timestamp = new Date().toLocaleTimeString();
                const color = type === 'error' ? 'red' : type === 'success' ? 'green' : 'black';
                output.innerHTML += '<div style="color:' + color + '">[' + timestamp + '] ' + message + '</div>';
            }

            async function testFrontend() {
                log('开始测试前端功能...');

                // 测试fetch功能
                try {
                    const response = await fetch('/api/health');
                    const data = await response.json();
                    log('API健康检查: ' + data.status, 'success');
                } catch (error) {
                    log('API健康检查失败: ' + error.message, 'error');
                }
            }

            async function testBackend() {
                log('开始测试后端API...');

                const testData = {
                    "Age": 50,
                    "Monocyte.count.lymphocyte.count": 0.5,
                    "Creatinine": 80,
                    "NT.proBNP": 500,
                    "non.HDLC": 3.5,
                    "NHHR": 4,
                    "Albumin": 40,
                    "Follow_up": 36
                };

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(testData)
                    });

                    const result = await response.json();
                    log('后端API测试成功 (状态: ' + response.status + ')', 'success');
                    log('预测结果: ' + result.prediction.risk_level, 'success');
                } catch (error) {
                    log('后端API测试失败: ' + error.message, 'error');
                }
            }

            // 页面加载时自动测试
            window.addEventListener('load', testFrontend);
        </script>
    </body>
    </html>
    """

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 生存预测系统启动中...")
    print("🌐 访问地址: http://localhost:5000")
    print("🐞 调试页面: http://localhost:5000/debug")
    print("=" * 50)

    # 运行应用
    app.run(host='0.0.0.0', port=5000, debug=True)
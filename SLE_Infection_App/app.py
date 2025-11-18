# ==============================================================================
# 脚本名: app.py
# 目  的: SLE Infection Risk Prediction Web App
# 特  点: 英文界面, HCQ选项, SHAP力图 (v5 - 优化结果布局)
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import shap
import streamlit.components.v1 as components
import matplotlib.pyplot as plt  # 导入 Matplotlib


# --- 1. 加载所有必要的资产 (模型, 解释器, 基线值) ---
@st.cache_resource
def load_assets():
    """
    Load the serialized model, SHAP explainer, and expected value.
    """
    model_path = Path("sle_infection_model.joblib")
    explainer_path = Path("shap_explainer.joblib")
    expected_value_path = Path("shap_expected_value.joblib")

    if not all([model_path.exists(), explainer_path.exists(), expected_value_path.exists()]):
        st.error("Error: Model or SHAP files not found.")
        st.error(
            "Please ensure sle_infection_model.joblib, shap_explainer.joblib, and shap_expected_value.joblib are in the same folder as app.py.")
        return None, None, None

    try:
        model = joblib.load(model_path)
        explainer = joblib.load(explainer_path)
        expected_value = joblib.load(expected_value_path)
        return model, explainer, expected_value
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        return None, None, None


model, explainer, expected_value = load_assets()

# --- 2. 定义固定的阈值 ---
MODEL_THRESHOLD = 0.412
# 定义特征名称（必须与训练时一致）
FEATURE_NAMES = [
    'Prednisone_Equivalent_Doses', 'Albumin', 'D_dimer', 'HCQ',
    'Cystatin_C', 'Glucose', 'Hemoglobin', 'Alpha1_Globulin', 'CRP'
]

# --- 3. 设置应用界面 (全英文) ---
st.set_page_config(page_title="SLE Infection Risk Predictor", layout="wide")
st.title('⚕️ SLE Infection Risk Predictor')
st.markdown(
    "This machine learning tool predicts the risk of infection in patients with Systemic Lupus Erythematosus (SLE).")
st.markdown("---")

# --- 4. 创建输入表单 ---
with st.form(key="prediction_form"):
    st.subheader("Please enter the patient's clinical indicators:")

    col1, col2, col3 = st.columns(3)

    with col1:
        prednisone = st.number_input(
            label="Prednisone Equivalent Doses (mg/day)",
            min_value=0.0,
            value=10.0,
            step=2.5
        )
        albumin = st.number_input(
            label="Albumin (g/L)",
            min_value=10.0,
            value=39.0,
            step=0.1
        )
        d_dimer = st.number_input(
            label="D-dimer (mg/L)",
            min_value=0.0,
            value=0.5,
            step=0.1
        )

    with col2:
        hcq_selection = st.selectbox(
            label="Hydroxychloroquine (HCQ) Use",
            options=["Not Using", "Using"]
        )
        cystatin_c = st.number_input(
            label="Cystatin C (mg/L)",
            min_value=0.0,
            value=1.0,
            step=0.1
        )
        glucose = st.number_input(
            label="Glucose (mmol/L)",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

    with col3:
        hemoglobin = st.number_input(
            label="Hemoglobin (g/L)",
            min_value=30.0,
            value=120.0,
            step=1.0
        )
        alpha1_globulin = st.number_input(
            label="Alpha1 Globulin (%)",
            min_value=0.0,
            value=3.0,
            step=0.1
        )
        crp = st.number_input(
            label="CRP (mg/dL)",
            min_value=0.0,
            value=0.5,
            step=0.1
        )

    submit_button = st.form_submit_button(label="Predict Risk")

# --- 5. 处理预测逻辑 (包含SHAP力图) ---
if submit_button and model is not None and explainer is not None and expected_value is not None:

    hcq_value = 1 if hcq_selection == "Using" else 0

    input_data = {
        'Prednisone_Equivalent_Doses': [prednisone],
        'Albumin': [albumin],
        'D_dimer': [d_dimer],
        'HCQ': [hcq_value],
        'Cystatin_C': [cystatin_c],
        'Glucose': [glucose],
        'Hemoglobin': [hemoglobin],
        'Alpha1_Globulin': [alpha1_globulin],
        'CRP': [crp]
    }
    input_df = pd.DataFrame(input_data, columns=FEATURE_NAMES)

    try:
        # (B) 预测概率
        probability = model.predict_proba(input_df)[0][1]
        prob_percentage = probability * 100

        # (C) 显示预测结果
        st.subheader("--- Prediction Result ---")

        # 【修改】使用 H3 标题 (###) 和 st.error/st.success 来合并显示
        if probability >= MODEL_THRESHOLD:
            # 在一个红框 (st.error) 中显示H3大小的文本
            st.error(f"### {prob_percentage:.2f} %   —   High Risk")
            # 紧接着显示H3大小的推荐 (st.warning 是黄框)
            st.warning("### Close monitoring of infection indicators and clinical intervention are recommended.")
        else:
            # 在一个绿框 (st.success) 中显示H3大小的文本
            st.success(f"### {prob_percentage:.2f} %   —   Low Risk")
            # 紧接着显示H3大小的推荐 (st.info 是蓝框)
            st.info("### Please continue routine follow-up and monitoring.")

        # (D) 计算并显示SHAP力图 (使用 Matplotlib 版本)
        st.subheader("Prediction Contribution Analysis (SHAP Plot)")
        st.markdown(
            "This plot shows how each feature contributed to pushing the prediction from the baseline (average risk) to the final output. Red features increase risk, blue features decrease risk.")

        # 1. 标准化输入数据
        scaler = model.named_steps['scaler']
        input_df_scaled = scaler.transform(input_df)

        # 2. 计算新输入的SHAP值
        shap_values_new = explainer.shap_values(input_df_scaled)

        # 3. 创建SHAP力图 (Matplotlib版本)
        force_plot_fig = shap.force_plot(
            expected_value,  # 基线值
            shap_values_new[0, :],  # 该样本的SHAP值
            input_df.iloc[0, :],  # 该样本的 *原始* 特征值 (用于显示)
            link="logit",  # 转换链接函数
            matplotlib=True,  # 【关键】告诉SHAP生成一个Matplotlib图
            show=False  # 【关键】不要让SHAP立即显示图像
        )

        # 4. 在Streamlit中渲染该Matplotlib图
        st.pyplot(force_plot_fig, bbox_inches='tight', dpi=150, use_container_width=True)
        # 显式关闭图像，防止在Streamlit中重叠
        plt.close(force_plot_fig)

    except Exception as e:
        st.error(f"An error occurred during prediction or SHAP analysis: {e}")

elif submit_button:
    st.error("Assets (Model/SHAP) could not be loaded. Prediction failed. Please check the logs.")
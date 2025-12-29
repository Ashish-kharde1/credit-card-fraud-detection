# Credit Card Fraud Detection Web App

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-ff69b4.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-card-fraud-detection-mlp.streamlit.app/)

An interactive web application built with Streamlit to detect fraudulent credit card transactions in real-time. This project uses a pre-trained **LightGBM (Light Gradient Boosting Machine)** model to classify transactions based on user-provided features.

The application serves as a user-friendly interface for the machine learning model trained in the accompanying Jupyter Notebook, `credit_card_fraud_detection.ipynb`.

## 🚀 Live Demo
You can try the live application deployed on Streamlit Community Cloud:

**[👉 Access the Live App Here](https://credit-card-fraud-detection-mlp.streamlit.app/)**

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Methodology](#-methodology)
- [Setup and Installation](#-setup-and-installation)
- [How to Use](#-how-to-use)
- [File Structure](#-file-structure)
- [License](#-license)

## 📌 Project Overview
This project addresses the critical task of identifying fraudulent credit card transactions. Due to the highly imbalanced nature of fraud data (fraudulent transactions are rare), a specialized approach is required. This application encapsulates a trained LightGBM model, providing an intuitive UI for real-time predictions with **transparent SHAP-based explainability**.

**Why Explainability Matters:**
In financial and fraud detection systems, model decisions must be auditable and understandable. A black-box prediction without explanation is insufficient for regulatory compliance, customer trust, and operational reliability. This application transforms the model into a trustworthy, decision-support tool by providing human-interpretable insights into each prediction.

Users can input transaction details, and the app will return:
- A fraud probability score with clear classification (Fraudulent or Legitimate)
- **Detailed SHAP explanations showing which features most strongly influenced the decision**
- Visual breakdowns of positive and negative contributions to the prediction
- Complete feature impact analysis for full transparency

## ✨ Features
- **Real-Time Prediction**: Instantly classify transactions as fraudulent or legitimate.
- **🔍 SHAP-Based Explainability**: Understand exactly which features drove each prediction with transparent, model-agnostic explanations.
- **Interactive UI**: An intuitive sidebar allows users to input all necessary transaction features.
- **Probability Score**: Displays the model's confidence in its prediction as a probability score.
- **Feature Engineering**: Automatically calculates derived features like `distance` (using the Haversine formula) and time-based features from user input.
- **Detailed Feedback**: Shows the engineered features that were sent to the model for prediction.
- **Audit Trail**: Complete traceability of model decisions for compliance and accountability.
- **Easy Deployment**: Includes a Dev Container configuration for one-click setup in environments like GitHub Codespaces.

## 💻 Technology Stack
- **Backend & ML**: Python
- **ML Model**: LightGBM
- **Web Framework**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Core ML Library**: Scikit-learn
- **Development Environment**: VS Code, GitHub Codespaces

## ⚙️ Methodology
The LightGBM model was trained and evaluated following a systematic machine learning workflow in the `credit_card_fraud_detection.ipynb` notebook. The key steps were:

1.  **Data Loading**: The model was trained on the `fraudTrain.csv` dataset.
2.  **Data Cleaning**: Dropped irrelevant columns (e.g., `cc_num`, `first`, `last`, `trans_num`) and handled missing values.
3.  **Feature Engineering**:
    - **Age Calculation**: Calculated the cardholder's age from their date of birth (`dob`).
    - **Transaction Distance**: Computed the geographical distance between the cardholder's location and the merchant's location using the Haversine formula.
    - **Time-Based Features**: Extracted `hour`, `day`, `month`, and `weekday` from the transaction timestamp to capture temporal patterns.
4.  **Data Preprocessing**:
    - **Label Encoding**: Converted categorical features (`category`, `gender`, `city`, `state`, `job`) into numerical representations.
5.  **Model Training**:
    - A LightGBM classifier was chosen for its high performance, speed, and ability to handle large datasets.
    - The model was trained with parameters optimized for the imbalanced dataset, including `is_unbalance=True`.
6.  **Model Evaluation**: The model achieved an **AUC of ~0.9995** on the validation set, demonstrating excellent performance in distinguishing between fraudulent and legitimate transactions.
7.  **Model Serialization**: The final trained model was saved as `lgb_model.pkl` for use in this Streamlit application.

## 🔍 Explainability Through SHAP

**What is SHAP?**

SHAP (SHapley Additive exPlanations) is a game-theoretic approach to explain the output of machine learning models. It calculates the contribution of each feature to the final prediction by considering all possible combinations of feature values, ensuring fair and theoretically sound attributions.

**Why SHAP for Fraud Detection?**

1. **Local Interpretability**: Explains individual predictions, not just global model behavior
2. **Theoretical Soundness**: Based on Shapley values from cooperative game theory
3. **Feature Attribution**: Clearly shows which features pushed the prediction toward fraud or legitimacy
4. **Regulatory Compliance**: Provides audit trails and explainability required by financial regulations (e.g., GDPR, Fair Lending Laws)
5. **Trust & Transparency**: Builds confidence in the model by making decisions understandable

**How It Works in This Application:**

- For each transaction, SHAP computes how much each feature contributed to moving the prediction away from the baseline
- **Red indicators** (positive SHAP values) mean the feature increased fraud risk
- **Green indicators** (negative SHAP values) mean the feature increased legitimacy
- Features are ranked by absolute impact, showing which factors mattered most
- Users see a clear breakdown of the model's reasoning

## 🚀 Setup and Installation
Follow these steps to run the application on your local machine.

**Prerequisites:**
- Python 3.9+
- `git`

**Step-by-step instructions:**

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Ashish-kharde1/credit-card-fraud-detection.git
    cd credit-card-fraud-detection
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```
    
    > **Notes:**
    > - The `requirements.txt` includes `shap` for explainability.
    > - **NumPy/Numba compatibility**: Some SHAP components depend on Numba, which requires NumPy ≤ 2.3. If you see an error like "Numba needs NumPy 2.3 or less. Got NumPy 2.4", fix it with:
    >   ```bash
    >   .\venv\Scripts\activate
    >   pip install "numpy<=2.3" --force-reinstall
    >   ```
    > - If you encounter compilation issues, ensure you have a C/C++ compiler available.

4.  **Add Required Files:**
    > **IMPORTANT**: The following files are required to run the application but are not included in the repository due to their size or because they are generated artifacts.
    >
    > - `lgb_model.pkl`: The trained model file. You must generate this by running the `credit_card_fraud_detection.ipynb` notebook.
    > - `fraudTrain.csv`: The training dataset. Download it from the [Credit Card Fraud Detection Dataset on Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and place it in the root directory of this project.
> - `encoders.pkl`: The persisted categorical encoders fitted on the training data. Build them once with:
>   ```bash
>   python build_encoders.py --data fraudTrain.csv --out encoders.pkl
>   ```
>
> Your project directory should look like this before running the app:
> ```
> ├── app.py
> ├── fraudTrain.csv      <-- Add this file
> ├── lgb_model.pkl       <-- Add this file
> ├── encoders.pkl        <-- Generated once via build_encoders.py
> ├── requirements.txt
> └── ... (other files)
> ```

5.  **Generate encoders (one time, after you have the data):**
    ```bash
    python build_encoders.py --data fraudTrain.csv --out encoders.pkl
    ```

6.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```
    Your browser should automatically open a new tab with the application running.

### 🔧 Troubleshooting

- **ModuleNotFoundError: shap**
    - Ensure the virtual environment is active and install SHAP:
        ```bash
        .\venv\Scripts\activate
        pip install shap
        ```

- **ImportError: Numba needs NumPy 2.3 or less**
    - Downgrade NumPy in the active venv:
        ```bash
        .\venv\Scripts\activate
        pip install "numpy<=2.3" --force-reinstall
        ```
    - Restart Streamlit after changing packages:
        ```bash
        Ctrl+C  # stop current Streamlit
        streamlit run app.py
        ```

- **Streamlit cache error about hashing LightGBM model**
    - If you customize the explainer function, prefix non-hashable arguments with an underscore in cached functions to tell Streamlit not to hash them:
        ```python
        @st.cache_resource
        def get_shap_explainer(_model, ...):
                ...
        ```
    - The app already uses this pattern; this note is for custom modifications.

## 📖 How to Use
1.  Navigate to the **[Live Demo](https://credit-card-fraud-detection-mlp.streamlit.app/)**.
2.  Use the sidebar on the left to enter the details of the transaction you want to evaluate.
3.  Fill in all the fields under "Transaction Details," "Cardholder Information," and "Location Details."
4.  Click the **Detect Fraud** button.
5.  The application will display:
    - **Prediction Result**: Fraud or Legitimate classification with probability score
    - **SHAP Explainability Analysis**: 
      - Top contributing features ranked by impact
      - Visual breakdown of which features pushed toward fraud vs. legitimacy
      - Detailed explanation text describing the model's reasoning
      - Feature impact chart showing positive and negative contributions
      - Advanced analysis metrics for deeper understanding

## 📂 File Structure
```
credit-card-fraud-detection/
│
├── .devcontainer/
│   └── devcontainer.json
├── .git/
├── .gitignore
├── app.py
├── shap_explainer.py
├── build_encoders.py
├── encoding_utils.py
├── credit_card_fraud_detection.ipynb
├── fraudTrain.csv
├── lgb_model.pkl
├── encoders.pkl
├── IMPLEMENTATION_SUMMARY.md
├── LICENSE
├── README.md
├── requirements.txt
├── venv/
└── __pycache__/
```

## 🧩 Encoder Persistence
- Encoders are fitted once on the training data via `build_encoders.py`, producing `encoders.pkl`.
- The Streamlit app reuses the same encoders to keep category-to-index mappings consistent with training.
- Any unseen category at inference is mapped to a dedicated `__UNKNOWN__` token to avoid crashes and drift.

## 🔧 Technical Architecture

### SHAP Integration

The application integrates SHAP explainability through the `shap_explainer.py` module:

**Key Components:**
- **TreeExplainer**: Fast, tree-specific SHAP implementation for LightGBM
- **SHAP Value Computation**: Calculates feature contributions for individual predictions
- **Explainability Visualizations**: 
  - Feature contribution rankings
  - Impact charts showing positive/negative contributions
  - Force plot style visualizations
  - Advanced metrics and analytics

**Performance Considerations:**
- SHAP explainability is computed on-demand for each prediction
- TreeExplainer for LightGBM is optimized for fast computation
- Background data sampling ensures reasonable computation times
- Caching of explainer objects reduces overhead

### Scalability & Reliability

- **Error Handling**: Graceful fallback if SHAP computation fails; predictions remain available
- **Async Computation**: Spinner UI provides user feedback during explanation generation
- **Memory Efficiency**: Explainer is cached to avoid recomputation

## 📜 License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🎓 Learning Resources: Understanding SHAP

For deeper understanding of SHAP and model explainability:

- **[SHAP GitHub Repository](https://github.com/slundberg/shap)**: Official SHAP implementation and documentation
- **[SHAP Paper](https://arxiv.org/abs/1705.07874)**: "A Unified Approach to Interpreting Model Predictions" by Lundberg & Lee
- **[Interpretable Machine Learning Book](https://christophgoldsworthy.com/interpretable-ml/)**: Comprehensive guide to interpretability techniques
- **[LIME vs SHAP](https://github.com/slundberg/shap#comparison-to-lime)**: Comparison with alternative explainability methods

## 🤝 Contributing

Contributions are welcome! Areas for potential enhancement:

- Advanced SHAP visualizations (dependency plots, interaction effects)
- Multi-model comparison explanations
- Batch transaction analysis
- Custom thresholds and risk scoring
- Integration with additional explainability methods (LIME, TCAV)

## 📧 Support

For issues, questions, or feature requests, please open an issue on GitHub or contact the maintainers.
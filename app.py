import os
from dotenv import load_dotenv

# --- Load Environment Variables FIRST ---
# This must happen before importing evaluator, which depends on the keys.
# Make loading .env file robust by providing an absolute path.
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path)

import streamlit as st
import pandas as pd
from evaluator import evaluate_models, MODEL_CONFIG

# --- Page Configuration ---
st.set_page_config(
    page_title="LLM Cost & Latency Evaluator",
    page_icon="🤖",
    layout="wide"
)

# --- Helper Functions ---
def check_api_keys():
    """Checks if the required API keys are set as environment variables."""
    missing_keys = []
    # Check which providers are in use based on selected models
    providers_in_use = {MODEL_CONFIG[model]['provider'] for model in st.session_state.get('models_to_test', [])}
    
    if 'google' in providers_in_use and not os.getenv("GOOGLE_API_KEY"):
        missing_keys.append("GOOGLE_API_KEY")
    if 'openai' in providers_in_use and not os.getenv("OPENAI_API_KEY"):
        missing_keys.append("OPENAI_API_KEY")
    if 'anthropic' in providers_in_use and not os.getenv("ANTHROPIC_API_KEY"):
        missing_keys.append("ANTHROPIC_API_KEY")
        
    return missing_keys

# --- UI Layout ---
st.title("🤖 LLM Cost & Latency Evaluator")
st.markdown("""
This tool evaluates the performance of different Large Language Models (LLMs) on your data.
1.  **Provide your API keys** in a `.env` file in the same directory (e.g., `OPENAI_API_KEY="sk-..."`).
2.  **Select the models** you want to test.
3.  **Upload a CSV file** with your data.
4.  **Write a prompt template** using column names from your CSV file in curly braces (e.g., `{column_name}`).
5.  **Run the evaluation** and see the results.
""")

# --- Sidebar for Inputs ---
with st.sidebar:
    st.header("⚙️ Configuration")

    # 1. Model Selection
    available_models = list(MODEL_CONFIG.keys())
    selected_models = st.multiselect(
        "Select Models to Evaluate",
        options=available_models,
        default=available_models[:2], # Default to first two models
        key='models_to_test'
    )

    # 2. CSV File Upload
    uploaded_file = st.file_uploader("Upload Your Data (CSV)", type="csv")

    # 3. Prompt Template
    st.subheader("Prompt Template")
    st.info("Use curly braces `{}` to insert data from your CSV columns.")
    default_prompt = "Summarize the following customer review in one sentence: {review}"
    prompt_template = st.text_area(
        "Enter your prompt template here:",
        value=default_prompt,
        height=150,
        help="Example: If your CSV has a 'review' column, you can use `{review}` in the prompt."
    )

    # 4. Run Button
    run_button = st.button("🚀 Run Evaluation", use_container_width=True)

# --- Main Area for Results ---
if run_button:
    # --- Input Validation ---
    missing_keys = check_api_keys()
    if missing_keys:
        st.error(f"Missing API Key(s) for selected models. Please set: {', '.join(missing_keys)}")
    elif not selected_models:
        st.warning("Please select at least one model to evaluate.")
    elif uploaded_file is None:
        st.warning("Please upload a CSV file.")
    elif not prompt_template:
        st.warning("Please enter a prompt template.")
    else:
        try:
            df = pd.read_csv(uploaded_file)
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head())

            with st.spinner("Evaluation in progress... This may take a while."):
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def update_progress(fraction, text):
                    progress_bar.progress(fraction)
                    status_text.text(text)

                summary_results, detailed_results = evaluate_models(
                    models_to_test=selected_models,
                    prompt_template=prompt_template,
                    df=df,
                    progress_callback=update_progress
                )
                
                # Store results in session state to persist them
                st.session_state['summary_results'] = summary_results
                st.session_state['detailed_results'] = detailed_results
                st.session_state['original_df'] = df
            
            status_text.success("Evaluation Complete!")
            progress_bar.empty()

        except ValueError as e:
            st.error(f"Configuration Error: {e}")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

if 'summary_results' in st.session_state and st.session_state['summary_results']:
    st.subheader("📊 Evaluation Results")
    
    # --- Currency Conversion ---
    currency_options = {"USD 🇺🇸": "USD", "INR 🇮🇳": "INR"}
    selected_currency_display = st.selectbox(
        "Select Currency",
        options=list(currency_options.keys()),
        index=0 # Default to USD
    )
    selected_currency = currency_options[selected_currency_display]

    CONVERSION_RATE_USD_TO_INR = 90.0
    currency_symbol = "₹" if selected_currency == "INR" else "$"
    conversion_rate = CONVERSION_RATE_USD_TO_INR if selected_currency == "INR" else 1.0

    summary_df = pd.DataFrame(st.session_state['summary_results'])
    detailed_results = st.session_state['detailed_results']
    original_df = st.session_state['original_df']

    # Create tabs for summary and detailed views
    tab_names = ["📊 Summary"] + [f"{model}" for model in summary_df["Model"]]
    tabs = st.tabs(tab_names)

    # Summary Tab
    with tabs[0]:
        st.markdown("### Overall Performance Metrics")
        summary_display_df = summary_df.copy()

        # Apply currency conversion
        avg_cost_col = f"Avg. Cost per Row ({currency_symbol})"
        total_cost_col = f"Total Cost ({currency_symbol})"
        
        summary_display_df[avg_cost_col] = summary_display_df["Avg. Cost per Row ($)"] * conversion_rate
        summary_display_df[total_cost_col] = summary_display_df["Total Cost ($)"] * conversion_rate
        
        # Format for display
        summary_display_df["Avg. Latency (s)"] = summary_display_df["Avg. Latency (s)"].map('{:.4f}'.format)
        summary_display_df[avg_cost_col] = summary_display_df[avg_cost_col].map(lambda x: f"{currency_symbol}{x:,.8f}")
        summary_display_df[total_cost_col] = summary_display_df[total_cost_col].map(lambda x: f"{currency_symbol}{x:,.6f}")
        
        # Drop original cost columns and select final columns
        final_summary_cols = ["Model", "Provider", "Avg. Latency (s)", avg_cost_col, total_cost_col]
        st.dataframe(summary_display_df[final_summary_cols], use_container_width=True, hide_index=True)

    # Detailed Tabs for each model
    for i, model_name in enumerate(summary_df["Model"]):
        with tabs[i+1]:
            st.markdown(f"### Row-wise Results for {model_name}")
            if model_name in detailed_results:
                model_details_df = detailed_results[model_name].copy()
                
                # Apply currency conversion
                cost_col_display = f"Cost ({currency_symbol})"
                model_details_df[cost_col_display] = model_details_df["Cost ($)"] * conversion_rate
                full_details_df = pd.concat([original_df.reset_index(drop=True), model_details_df.reset_index(drop=True)], axis=1)
                
                # Format numbers for display
                full_details_df[cost_col_display] = full_details_df[cost_col_display].map(lambda x: f"{currency_symbol}{x:,.8f}")
                full_details_df["Latency (s)"] = full_details_df["Latency (s)"].map('{:.4f}'.format)                
                # Drop original cost column
                full_details_df = full_details_df.drop(columns=["Cost ($)"])
                st.dataframe(full_details_df, use_container_width=True, hide_index=True)
            else:
                st.warning(f"No detailed results available for {model_name}.")

elif not run_button:
     st.info("Configure your evaluation in the sidebar and click 'Run Evaluation'.")
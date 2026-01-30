import os
import time
import google.generativeai as genai
from openai import OpenAI, RateLimitError
import anthropic
import pandas as pd
from typing import List, Dict, Any, Tuple

# --- Model Configurations ---
# Prices are in USD per 1 million tokens.
# Find the latest pricing on the official OpenAI and Google AI websites.
# Note: The models you mentioned (Gemini 2.5/3, GPT 5.2) are not yet released.
# I've used current, powerful models. You can easily update this dictionary.
MODEL_CONFIG = {
    "gemini-2.5-flash": {
        "provider": "google",
        "pricing": {"input": 0.3, "output": 2.5},
    },
    "gpt-4o": {
        "provider": "openai",
        "pricing": {"input": 5.00, "output": 15.00},
    },
    "gpt-3.5-turbo": {
        "provider": "openai",
        "pricing": {"input": 0.50, "output": 1.50},
    },
    # # Example for Anthropic's Claude 3 Opus
    # "claude-3-opus-20240229": {
    #     "provider": "anthropic",
    #     "pricing": {"input": 15.00, "output": 75.00},
    # },
    "gemini-3-flash-preview": {
        "provider": "google",
        "pricing": {"input": 0.5, "output": 3},
    },    
}

# --- API Client Initialization ---
# Initialize clients once at the module level for efficiency.

# Configure Google client if key is present
if os.getenv("GOOGLE_API_KEY"):
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize other clients, they will be None if the key is not set
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")) if os.getenv("ANTHROPIC_API_KEY") else None

# Cache for generative models to avoid re-creating them
_model_cache = {}

# --- API Call Functions ---

def call_gemini(model_name: str, prompt: str) -> Tuple[str, int, int]:
    """Calls the Gemini API and returns response, input tokens, and output tokens."""
    try:
        if model_name not in _model_cache:
            _model_cache[model_name] = genai.GenerativeModel(model_name)
        model = _model_cache[model_name]
        response = model.generate_content(prompt)
        
        input_tokens = response.usage_metadata.prompt_token_count
        output_tokens = response.usage_metadata.candidates_token_count
        
        return response.text, input_tokens, output_tokens
    except AttributeError:
        # This happens if genai was not configured due to missing key
        return "Error: GOOGLE_API_KEY not configured.", 0, 0
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return f"Error: {e}", 0, 0

def call_openai(model_name: str, prompt: str) -> Tuple[str, int, int]:
    """Calls the OpenAI API and returns response, input tokens, and output tokens."""
    if not openai_client:
       return "Error: OPENAI_API_KEY not configured.", 0, 0
    try:
        response = openai_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        response_text = response.choices[0].message.content
        return response_text, input_tokens, output_tokens
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return f"Error: {e}", 0, 0

def call_anthropic(model_name: str, prompt: str) -> Tuple[str, int, int]:
    """Calls the Anthropic API and returns response, input tokens, and output tokens."""
    if not anthropic_client:
        return "Error: ANTHROPIC_API_KEY not configured.", 0, 0
    try:
        response = anthropic_client.messages.create(
            model=model_name,
            max_tokens=4096, # A reasonable max for outputs
            messages=[{"role": "user", "content": prompt}],
        )
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        # Anthropic's response is a list of content blocks
        response_text = "".join(block.text for block in response.content)
        return response_text, input_tokens, output_tokens
    except Exception as e:
        print(f"Error calling Anthropic API: {e}")
        return f"Error: {e}", 0, 0

# --- Main Evaluation Logic ---

def evaluate_models(
    models_to_test: List[str],
    prompt_template: str,
    df: pd.DataFrame,
    progress_callback=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, pd.DataFrame]]:
    """
    Evaluates a list of models on a given prompt and data.
    Returns a tuple containing:
    1. A list of summary statistics for each model.
    2. A dictionary of detailed row-by-row results for each model.
    """
    summary_results = []
    detailed_results = {}
    total_runs = len(models_to_test) * len(df)
    run_count = 0

    for model_name in models_to_test:
        if model_name not in MODEL_CONFIG:
            print(f"Warning: Model '{model_name}' not configured. Skipping.")
            continue

        config = MODEL_CONFIG[model_name]
        provider = config["provider"]
        pricing = config["pricing"]

        total_latency = 0
        total_cost = 0
        model_row_results = []

        for index, row in df.iterrows():
            run_count += 1
            if progress_callback:
                progress_callback(run_count / total_runs, f"Evaluating {model_name} on row {index+1}/{len(df)}...")

            try:
                prompt = prompt_template.format(**row.to_dict())
            except KeyError as e:
                raise ValueError(f"Prompt placeholder {{{e.args[0]}}} not found in CSV columns. Available columns: {list(df.columns)}")

            start_time = time.time()

            if provider == "google":
                response_text, input_tokens, output_tokens = call_gemini(model_name, prompt)
            elif provider == "openai":
                response_text, input_tokens, output_tokens = call_openai(model_name, prompt)
            elif provider == "anthropic":
                response_text, input_tokens, output_tokens = call_anthropic(model_name, prompt)
            else:
                print(f"Provider '{provider}' not supported for model '{model_name}'. Skipping.")
                continue
            
            latency = time.time() - start_time
            cost = ((input_tokens / 1_000_000) * pricing["input"]) + ((output_tokens / 1_000_000) * pricing["output"])

            total_latency += latency
            total_cost += cost
            
            model_row_results.append({
                "Model Output": response_text,
                "Input Tokens": input_tokens,
                "Output Tokens": output_tokens,
                "Total Tokens": input_tokens + output_tokens,
                "Latency (s)": latency,
                "Cost ($)": cost,
            })

        avg_latency = total_latency / len(df) if len(df) > 0 else 0
        avg_cost_per_row = total_cost / len(df) if len(df) > 0 else 0

        summary_results.append({"Model": model_name, "Avg. Latency (s)": avg_latency, "Avg. Cost per Row ($)": avg_cost_per_row, "Total Cost ($)": total_cost, "Provider": provider.capitalize()})
        
        if model_row_results:
            detailed_results[model_name] = pd.DataFrame(model_row_results)

    return summary_results, detailed_results
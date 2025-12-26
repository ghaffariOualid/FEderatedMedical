#!/usr/bin/env python3
"""
Real-time Federated Learning Dashboard - Streamlit UI
"""
import streamlit as st
import pandas as pd
import json
import logging
from collections import defaultdict
from datetime import datetime
import sys
import torch

# Configure logging first
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from peft import PeftModel
    HAS_TRANSFORMERS = True
except ImportError as e:
    logger.warning(f"Transformers not fully loaded: {e}")
    HAS_TRANSFORMERS = False
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None
    PeftModel = None

# Add app to path
sys.path.insert(0, '/app')

import os
from src.config.config import config
from src.utils.kafka_utils import KafkaManager

# Override Kafka broker for local development if not set by environment
if not os.getenv("KAFKA_BOOTSTRAP_SERVERS") and not os.getenv("KAFKA_BROKER"):
    config.kafka.broker = "localhost:9092"
    
# Streamlit page config
st.set_page_config(
    page_title="FL Monitor",
    page_icon="🔬",
    layout="wide"
)

# Auto-refresh using rerun (Streamlit native)
import time
if 'last_update' not in st.session_state:
    st.session_state.last_update = time.time()
else:
    if time.time() - st.session_state.last_update > 5:  # 5 seconds
        st.session_state.last_update = time.time()
        st.rerun()

@st.cache_resource
def get_kafka_manager():
    """Get Kafka manager (cached across reruns)"""
    return KafkaManager(config.kafka.broker)

def initialize_session_state():
    """Initialize session state"""
    if 'metrics_buffer' not in st.session_state:
        st.session_state.metrics_buffer = defaultdict(list)
    if 'evaluation_buffer' not in st.session_state:
        st.session_state.evaluation_buffer = defaultdict(list)
    if 'last_round' not in st.session_state:
        st.session_state.last_round = 0
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'tokenizer' not in st.session_state:
        st.session_state.tokenizer = None

@st.cache_resource
def load_model():
    """Load T5 model with LoRA"""
    if not HAS_TRANSFORMERS:
        st.error("Transformers library not installed. Please rebuild with updated requirements.")
        return None, None, None
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(config.model.name)
        model = AutoModelForSeq2SeqLM.from_pretrained(config.model.name)
        
        # Try to load LoRA weights if available
        try:
            model = PeftModel.from_pretrained(model, "./shared/lora_adapter")
            logger.info("LoRA adapter loaded")
        except Exception as e:
            logger.warning(f"LoRA adapter not found, using base model: {e}")
        
        model.to(device)
        model.eval()
        
        return tokenizer, model, device
    except Exception as e:
        logger.error(f"Model loading error: {e}")
        return None, None, None

def consume_metrics(manager, timeout_ms=5000):
    """Consume metrics from Kafka"""
    consumer = None
    try:
        consumer = manager.connect_consumer(
            config.kafka.topic_metrics,
            group_id="dashboard-metrics",
            auto_offset_reset='earliest',
            timeout_ms=timeout_ms
        )
        
        count = 0
        for message in consumer:
            try:
                metric = json.loads(message.value)
                client_id = metric.get("client_id")
                round_num = metric.get("round")
                
                # Buffer metrics by round and client
                key = f"round_{round_num}_client_{client_id}"
                st.session_state.metrics_buffer[key].append(metric)
                count += 1
                
            except json.JSONDecodeError:
                pass
        
        logger.info(f"Consumed {count} metrics")
        return count
    except Exception as e:
        logger.error(f"Metrics consumption error: {e}")
        return 0
    finally:
        if consumer:
            consumer.close()

def consume_evaluation(manager, timeout_ms=5000):
    """Consume evaluation metrics from Kafka"""
    consumer = None
    try:
        consumer = manager.connect_consumer(
            config.kafka.topic_evaluation,
            group_id="dashboard-evaluation",
            auto_offset_reset='earliest',
            timeout_ms=timeout_ms
        )
        
        count = 0
        for message in consumer:
            try:
                eval_data = json.loads(message.value)
                round_num = eval_data.get("round")
                
                # Buffer evaluation by round
                key = f"round_{round_num}"
                st.session_state.evaluation_buffer[key].append(eval_data)
                count += 1
                
            except json.JSONDecodeError:
                pass
        
        logger.info(f"Consumed {count} evaluations")
        return count
    except Exception as e:
        logger.error(f"Evaluation consumption error: {e}")
        return 0
    finally:
        if consumer:
            consumer.close()

def get_latest_metrics():
    """Get latest metrics for display"""
    # Ensure session state is initialized
    if 'metrics_buffer' not in st.session_state:
        return pd.DataFrame()
    
    metrics_df = []
    
    for key, messages in st.session_state.metrics_buffer.items():
        if messages:
            latest = messages[-1]
            metrics_df.append({
                "Timestamp": datetime.now().isoformat(),
                "Round": latest.get("round"),
                "Client": latest.get("client_id"),
                "Domain": latest.get("domain", "Unknown"),
                "Type": latest.get("type", "training"),
                "Loss": latest.get("loss"),
                "Avg Loss": latest.get("avg_loss")
            })
    
    return pd.DataFrame(metrics_df) if metrics_df else pd.DataFrame()

def get_latest_evaluation():
    """Get latest evaluation metrics"""
    # Ensure session state is initialized
    if 'evaluation_buffer' not in st.session_state:
        return pd.DataFrame()
    
    eval_df = []
    
    for key, messages in st.session_state.evaluation_buffer.items():
        if messages:
            latest = messages[-1]
            eval_df.append({
                "Round": latest.get("round"),
                "ROUGE-1": latest.get("rouge1", 0),
                "ROUGE-2": latest.get("rouge2", 0),
                "ROUGE-L": latest.get("rougeL", 0),
                "Timestamp": latest.get("timestamp", "")
            })
    
    return pd.DataFrame(eval_df) if eval_df else pd.DataFrame()

def main():
    """Main dashboard"""
    st.title("🔬 Federated Learning Monitor")
    st.markdown("---")
    
    initialize_session_state()
    kafka_manager = get_kafka_manager()
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        num_clients = config.fl.num_clients
        st.metric("Total Clients", num_clients, help="Number of FL participants")
    
    with col2:
        num_rounds = config.fl.num_rounds
        st.metric("Training Rounds", num_rounds, help="Total FL rounds configured")
    
    with col3:
        model_name = config.model.name
        st.metric("Model", model_name.split("/")[-1] if "/" in model_name else model_name)
    
    st.markdown("---")
    
    # Refresh section
    refresh_col1, refresh_col2 = st.columns([3, 1])
    with refresh_col1:
        st.subheader("📊 Real-time Data Stream")
    with refresh_col2:
        if st.button("🔄 Refresh", key="refresh_button"):
            st.rerun()
    
    # Consume new data
    metrics_count = consume_metrics(kafka_manager)
    eval_count = consume_evaluation(kafka_manager)
    
    if metrics_count > 0 or eval_count > 0:
        st.info(f"✓ Fetched {metrics_count} metrics, {eval_count} evaluations")
    
    # Metrics table
    st.subheader("📈 Client Training Metrics")
    metrics_df = get_latest_metrics()
    
    if not metrics_df.empty:
        # Filter to show only latest entries per round/client
        latest_metrics = metrics_df.sort_values("Timestamp").drop_duplicates(
            subset=["Round", "Client", "Domain"], keep="last"
        )
        
        st.dataframe(
            latest_metrics[["Round", "Client", "Domain", "Type", "Loss", "Avg Loss"]],
            use_container_width=True,
            hide_index=True
        )
        
        # Loss chart
        st.subheader("📉 Loss Curves")
        chart_data = latest_metrics[["Round", "Client", "Domain", "Avg Loss"]].copy()
        chart_data = chart_data[chart_data["Avg Loss"].notna()]
        
        if not chart_data.empty:
            chart_data = chart_data.sort_values("Round")
            
            # Separate by domain
            for domain in chart_data["Domain"].unique():
                domain_data = chart_data[chart_data["Domain"] == domain].sort_values("Round")
                if not domain_data.empty:
                    st.line_chart(
                        domain_data.set_index("Round")["Avg Loss"]
                    )
                    st.caption(f"{domain} domain loss over rounds")
    else:
        st.warning("Waiting for training metrics...")
    
    # Evaluation metrics
    st.subheader("🎯 Evaluation Metrics (ROUGE)")
    eval_df = get_latest_evaluation()
    
    if not eval_df.empty:
        st.dataframe(
            eval_df,
            use_container_width=True,
            hide_index=True
        )
        
        # ROUGE chart
        rouge_data = eval_df[["Round", "ROUGE-1", "ROUGE-2", "ROUGE-L"]].copy()
        if not rouge_data.empty:
            rouge_data = rouge_data.sort_values("Round").set_index("Round")
            st.line_chart(rouge_data)
            st.caption("ROUGE scores over rounds")
    else:
        st.info("Evaluation results will appear after first round completion")
    
    # System info
    st.markdown("---")
    st.subheader("⚙️ System Configuration")
    
    sys_col1, sys_col2, sys_col3 = st.columns(3)
    
    with sys_col1:
        st.markdown(f"""
        **Model Configuration:**
        - Model: {config.model.name}
        - Input Length: {config.model.max_input_length}
        - Target Length: {config.model.max_target_length}
        """)
    
    with sys_col2:
        st.markdown(f"""
        **LoRA Configuration:**
        - Rank: {config.lora.r}
        - Alpha: {config.lora.alpha}
        - Dropout: {config.lora.dropout}
        """)
    
    # Auto-refresh
    st.markdown("---")
    st.caption("💡 Dashboard auto-updates every 5 seconds. Check Kafka topics: fl_metrics, fl_evaluation")
    
    # Model Testing Section
    st.markdown("---")
    st.subheader("🧪 Model Testing")
    
    with st.expander("Test T5 Model", expanded=False):
        col_test1, col_test2 = st.columns([2, 1])
        
        with col_test1:
            test_input = st.text_area(
                "Input text for model inference:",
                value="Summarize: Machine learning is a field of artificial intelligence...",
                height=100
            )
        
        with col_test2:
            st.write("**Model Settings:**")
            max_length = st.slider("Max output length", 10, 256, 128)
            num_beams = st.slider("Beam search", 1, 5, 1)
        
        if st.button("🚀 Run Inference"):
            with st.spinner("Loading model..."):
                tokenizer, model, device = load_model()
                
                if model is None:
                    st.error("Failed to load model")
                else:
                    try:
                        with st.spinner("Generating output..."):
                            # Tokenize input
                            inputs = tokenizer(
                                test_input,
                                max_length=config.model.max_input_length,
                                truncation=True,
                                return_tensors="pt"
                            ).to(device)
                            
                            # Generate
                            with torch.no_grad():
                                outputs = model.generate(
                                    **inputs,
                                    max_length=max_length,
                                    num_beams=num_beams,
                                    early_stopping=True
                                )
                            
                            # Decode
                            result = tokenizer.decode(outputs[0], skip_special_tokens=True)
                            
                            st.success("✓ Inference Complete")
                            st.markdown("**Output:**")
                            st.text(result)
                            
                            st.info(f"Input tokens: {inputs['input_ids'].shape[1]} | Output tokens: {outputs.shape[1]}")
                    
                    except Exception as e:
                        st.error(f"Inference error: {e}")
                        logger.error(f"Inference error: {e}")

if __name__ == "__main__":
    main()

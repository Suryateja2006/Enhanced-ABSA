"""
Streamlit Demo App for Enhanced TD-BERT ABSA

Interactive web interface for aspect-based sentiment analysis.
Supports single-target and multi-target inference with visualization.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os
import sys

# Add src/ to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import EnhancedTDBERT
from data import LabelMapper
from predict import (
    load_model,
    predict_single,
    predict_multi,
    find_target_in_sentence
)


# Page configuration
st.set_page_config(
    page_title="Enhanced TD-BERT ABSA Demo",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .positive {
        background-color: #C8E6C9;
        padding: 5px 10px;
        border-radius: 5px;
        color: #2E7D32;
        font-weight: bold;
    }
    .negative {
        background-color: #FFCDD2;
        padding: 5px 10px;
        border-radius: 5px;
        color: #C62828;
        font-weight: bold;
    }
    .neutral {
        background-color: #FFF9C4;
        padding: 5px 10px;
        border-radius: 5px;
        color: #F57F17;
        font-weight: bold;
    }
    .conflict {
        background-color: #E1BEE7;
        padding: 5px 10px;
        border-radius: 5px;
        color: #7B1FA2;
        font-weight: bold;
    }
    .target-box {
        background-color: #E3F2FD;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #1E88E5;
        margin: 10px 0;
    }
    .example-box {
        background-color: #F5F5F5;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        cursor: pointer;
    }
    .example-box:hover {
        background-color: #E0E0E0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_cached_model(checkpoint_path, device):
    """Load and cache the model."""
    try:
        model, args = load_model(checkpoint_path, device)
        tokenizer = AutoTokenizer.from_pretrained(args['model_name'])
        label_mapper = LabelMapper(num_classes=args['num_classes'])
        return model, tokenizer, label_mapper, args
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, None


def get_sentiment_color(label):
    """Get color for sentiment label."""
    colors = {
        'positive': '#4CAF50',
        'negative': '#F44336',
        'neutral': '#FFC107',
        'conflict': '#9C27B0'
    }
    return colors.get(label.lower(), '#757575')


def get_sentiment_emoji(label):
    """Get emoji for sentiment label."""
    emojis = {
        'positive': '😊',
        'negative': '😞',
        'neutral': '😐',
        'conflict': '😕'
    }
    return emojis.get(label.lower(), '❓')


def highlight_target(sentence, start, end):
    """Highlight target in sentence."""
    before = sentence[:start]
    target = sentence[start:end]
    after = sentence[end:]
    return f'{before}<span style="background-color: #FFEB3B; padding: 2px 4px; border-radius: 3px; font-weight: bold;">{target}</span>{after}'


def plot_probabilities(probabilities, prediction):
    """Create bar chart for probability distribution."""
    df = pd.DataFrame({
        'Sentiment': list(probabilities.keys()),
        'Probability': list(probabilities.values())
    })
    
    # Sort by probability
    df = df.sort_values('Probability', ascending=True)
    
    # Color bars based on sentiment
    colors = [get_sentiment_color(sent) for sent in df['Sentiment']]
    
    fig = go.Figure(go.Bar(
        x=df['Probability'],
        y=df['Sentiment'],
        orientation='h',
        marker=dict(color=colors),
        text=[f'{p:.2%}' for p in df['Probability']],
        textposition='auto',
    ))
    
    fig.update_layout(
        title='Sentiment Probabilities',
        xaxis_title='Probability',
        yaxis_title='',
        height=250,
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=False
    )
    
    fig.update_xaxes(range=[0, 1])
    
    return fig


def plot_multi_target_results(results):
    """Create comparison chart for multi-target results."""
    valid_targets = [t for t in results['targets'] if 'prediction' in t]
    
    if not valid_targets:
        return None
    
    df_data = []
    for target_info in valid_targets:
        for sentiment, prob in target_info['probabilities'].items():
            df_data.append({
                'Target': target_info['target'],
                'Sentiment': sentiment,
                'Probability': prob
            })
    
    df = pd.DataFrame(df_data)
    
    fig = px.bar(
        df,
        x='Target',
        y='Probability',
        color='Sentiment',
        barmode='group',
        color_discrete_map={
            'positive': '#4CAF50',
            'negative': '#F44336',
            'neutral': '#FFC107',
            'conflict': '#9C27B0'
        },
        text=df['Probability'].apply(lambda x: f'{x:.2%}'),
    )
    
    fig.update_layout(
        title='Multi-Target Sentiment Comparison',
        xaxis_title='',
        yaxis_title='Probability',
        height=400,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    fig.update_yaxes(range=[0, 1])
    
    return fig


def main():
    # Handle example selection BEFORE creating any widgets
    if '_temp_example' in st.session_state:
        temp_data = st.session_state.pop('_temp_example')
        # Set the widget keys directly so the widgets show the example values
        st.session_state['sentence_multi'] = temp_data['sentence']
        st.session_state['targets_multi'] = temp_data['targets']
    
    # Header
    st.markdown('<div class="main-header">🎯 Enhanced TD-BERT</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Aspect-Based Sentiment Analysis with DeBERTa-v3</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Available models dropdown
        available_models = {
            "Laptop 3-way": "outputs/models/laptop_3way/best_model.pt",
            "Laptop 4-way": "outputs/models/laptop_4way/best_model.pt",
            "Restaurant 3-way": "outputs/models/restaurant_3way/best_model.pt",
            "Restaurant 4-way": "outputs/models/restaurant_4way/best_model.pt",
            "Twitter": "outputs/models/tweet/best_model.pt",
            "Custom Path": ""
        }
        
        # Model selection dropdown
        selected_model = st.selectbox(
            "Select Model",
            options=list(available_models.keys()),
            index=0
        )
        
        # Model checkpoint path
        if selected_model == "Custom Path":
            checkpoint_path = st.text_input(
                "Model Checkpoint Path",
                value="outputs/models/laptop_3way/best_model.pt",
                help="Enter custom path to trained model checkpoint"
            )
        else:
            checkpoint_path = available_models[selected_model]
            st.text_input(
                "Model Checkpoint Path",
                value=checkpoint_path,
                disabled=True,
                help="Path to selected model"
            )
        
        # Device selection
        device_option = st.selectbox(
            "Device",
            ["CUDA (GPU)" if torch.cuda.is_available() else "CPU", "CPU"],
            index=0
        )
        device = 'cuda' if 'CUDA' in device_option and torch.cuda.is_available() else 'cpu'
        
        # Load model
        if os.path.exists(checkpoint_path):
            with st.spinner("Loading model..."):
                model, tokenizer, label_mapper, args = load_cached_model(checkpoint_path, device)
            
            if model is not None:
                st.success("✅ Model loaded successfully!")
                
                with st.expander("Model Info"):
                    st.write(f"**Encoder:** {args['model_name']}")
                    st.write(f"**Classes:** {args['num_classes']}")
                    st.write(f"**Dropout:** {args['dropout']}")
                    st.write(f"**Device:** {device}")
        else:
            st.error("❌ Checkpoint not found!")
            st.info("Please run training first or provide a valid checkpoint path.")
            model = None
    
    # Main content
    if model is None:
        st.warning("⚠️ Please load a trained model to start predictions.")
        st.info("""
        **To get started:**
        1. Train a model using: `scripts\\run_train.bat --dataset laptop_3way --batch_size 16 --num_epochs 6`
        2. Model checkpoint will be saved to: `outputs/models/laptop_3way/best_model.pt`
        3. Provide the checkpoint path in the sidebar
        
        **Available trained models:**
        - `outputs/models/laptop_3way/best_model.pt`
        - `outputs/models/laptop_4way/best_model.pt`
        - `outputs/models/restaurant_3way/best_model.pt`
        - `outputs/models/restaurant_4way/best_model.pt`
        - `outputs/models/tweet/best_model.pt`
        """)
        return
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Target", "🎯 Multi-Target", "📖 Examples"])
    
    # Tab 1: Single Target
    with tab1:
        st.subheader("Single Target Analysis")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            sentence_single = st.text_input(
                "Enter a sentence:",
                value="The camera quality is excellent",
                key="sentence_single"
            )
        
        with col2:
            target_single = st.text_input(
                "Target aspect:",
                value="camera quality",
                key="target_single"
            )
        
        if st.button("Analyze", key="analyze_single", type="primary"):
            if sentence_single and target_single:
                with st.spinner("Analyzing..."):
                    result = predict_single(
                        model, tokenizer, sentence_single, target_single,
                        label_mapper, device
                    )
                
                if 'error' in result:
                    st.error(f"❌ {result['error']}")
                else:
                    # Display result
                    st.markdown("---")
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        # Highlighted sentence
                        st.markdown("**Sentence with highlighted target:**")
                        highlighted = highlight_target(
                            sentence_single,
                            result['target_span'][0],
                            result['target_span'][1]
                        )
                        st.markdown(highlighted, unsafe_allow_html=True)
                    
                    with col2:
                        # Prediction box
                        emoji = get_sentiment_emoji(result['prediction'])
                        st.markdown(f"### {emoji} Prediction")
                        st.markdown(f"<div class='{result['prediction'].lower()}'>{result['prediction'].upper()}</div>", unsafe_allow_html=True)
                        st.metric("Confidence", f"{result['confidence']:.1%}")
                    
                    # Probability chart
                    st.plotly_chart(
                        plot_probabilities(result['probabilities'], result['prediction']),
                        use_container_width=True
                    )
                    
                    # Raw probabilities
                    with st.expander("View detailed probabilities"):
                        prob_df = pd.DataFrame({
                            'Sentiment': list(result['probabilities'].keys()),
                            'Probability': [f"{v:.4f}" for v in result['probabilities'].values()]
                        })
                        st.dataframe(prob_df, use_container_width=True)
            else:
                st.warning("Please enter both sentence and target.")
    
    # Tab 2: Multi-Target
    with tab2:
        st.subheader("Multi-Target Analysis")
        st.markdown("Analyze multiple aspects in the same sentence.")
        
        # Show success message if example was just loaded
        if st.session_state.get('_show_success', False):
            st.success("? Example loaded! You can now analyze it below.")
            st.session_state['_show_success'] = False
        
        sentence_multi = st.text_area(
            "Enter a sentence:",
            value="The camera is excellent but the battery life is terrible",
            height=80,
            key="sentence_multi"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            targets_input = st.text_area(
                "Enter targets (one per line):",
                value="camera\nbattery life",
                height=100,
                key="targets_multi"
            )
        
        with col2:
            st.markdown("**Tips:**")
            st.markdown("- Enter each target on a new line")
            st.markdown("- Targets must appear in the sentence")
            st.markdown("- Use exact text from sentence")
        
        if st.button("Analyze All", key="analyze_multi", type="primary"):
            targets = [t.strip() for t in targets_input.split('\n') if t.strip()]
            
            if sentence_multi and targets:
                with st.spinner("Analyzing multiple targets..."):
                    result = predict_multi(
                        model, tokenizer, sentence_multi, targets,
                        label_mapper, device
                    )
                
                if 'error' in result:
                    st.error(f"❌ {result['error']}")
                else:
                    st.markdown("---")
                    
                    # Display results for each target
                    valid_targets = [t for t in result['targets'] if 'prediction' in t]
                    
                    if valid_targets:
                        # Multi-target comparison chart
                        fig = plot_multi_target_results(result)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Individual target results
                        st.markdown("### Target-wise Results")
                        
                        for i, target_info in enumerate(result['targets']):
                            with st.container():
                                if 'error' in target_info:
                                    st.error(f"**{target_info['target']}**: {target_info['error']}")
                                else:
                                    col1, col2, col3 = st.columns([2, 1, 1])
                                    
                                    with col1:
                                        emoji = get_sentiment_emoji(target_info['prediction'])
                                        st.markdown(f"**{emoji} {target_info['target']}**")
                                    
                                    with col2:
                                        st.markdown(f"<div class='{target_info['prediction'].lower()}'>{target_info['prediction'].upper()}</div>", unsafe_allow_html=True)
                                    
                                    with col3:
                                        st.metric("", f"{target_info['confidence']:.1%}")
                                    
                                    # Probabilities in expander
                                    with st.expander(f"View probabilities for '{target_info['target']}'"):
                                        prob_df = pd.DataFrame({
                                            'Sentiment': list(target_info['probabilities'].keys()),
                                            'Probability': [f"{v:.4f}" for v in target_info['probabilities'].values()]
                                        })
                                        st.dataframe(prob_df, use_container_width=True)
                                
                                if i < len(result['targets']) - 1:
                                    st.markdown("---")
                    else:
                        st.warning("No valid targets found.")
            else:
                st.warning("Please enter both sentence and at least one target.")
    
    # Tab 3: Examples
    with tab3:
        st.subheader("Example Sentences")
        st.markdown("Click on an example to try it:")
        
        examples = [
            {
                "sentence": "The food was delicious but the service was slow",
                "targets": ["food", "service"],
                "type": "Restaurant"
            },
            {
                "sentence": "Great screen quality but poor battery life",
                "targets": ["screen quality", "battery life"],
                "type": "Laptop"
            },
            {
                "sentence": "The camera is amazing and the design is beautiful",
                "targets": ["camera", "design"],
                "type": "Phone"
            },
            {
                "sentence": "Terrible keyboard but excellent trackpad",
                "targets": ["keyboard", "trackpad"],
                "type": "Laptop"
            },
            {
                "sentence": "The ambience was perfect and the food was outstanding",
                "targets": ["ambience", "food"],
                "type": "Restaurant"
            },
            {
                "sentence": "The processor is fast but it overheats quickly",
                "targets": ["processor"],
                "type": "Laptop"
            }
        ]
        
        for i, example in enumerate(examples):
            with st.container():
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"**{example['type']}**: {example['sentence']}")
                    st.caption(f"Targets: {', '.join(example['targets'])}")
                
                with col2:
                    # Use a callback approach to avoid session_state modification after widget creation
                    if st.button(f"Try it", key=f"example_{i}"):
                        # Store the example data in a temporary state variable
                        st.session_state['_temp_example'] = {
                            'sentence': example['sentence'],
                            'targets': '\n'.join(example['targets'])
                        }
                        st.session_state['_show_success'] = True
                        st.rerun()
                
                st.markdown("---")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><strong>Enhanced TD-BERT</strong> - Aspect-Based Sentiment Analysis</p>
        <p>Powered by DeBERTa-v3-base with Target-Aware Attention and Multi-Target Interaction</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()

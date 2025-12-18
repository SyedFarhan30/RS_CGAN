# streamlit_app.py
import streamlit as st
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time

# ----------------------------
# Reproducibility
# ----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="CGAN Recommender System",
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
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .recommendation-item {
        background-color: #e3f2fd;
        padding: 0.5rem 1rem;
        border-radius: 0.3rem;
        margin: 0.2rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Data Functions
# ----------------------------
def make_dummy_interactions(num_users=50, num_items=200, positives_per_user=10):
    """Generate dummy user-item interactions"""
    user_pos = {}
    for u in range(num_users):
        pos = set(np.random.choice(num_items, size=positives_per_user, replace=False).tolist())
        user_pos[u] = pos
    return user_pos

class ImplicitPairDataset(Dataset):
    """Dataset for user-item pairs"""
    def __init__(self, user_pos):
        self.pairs = [(u, i) for u, items in user_pos.items() for i in items]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        u, i = self.pairs[idx]
        return torch.tensor(u, dtype=torch.long), torch.tensor(i, dtype=torch.long), torch.tensor(1.0)

# ----------------------------
# Model Definitions
# ----------------------------
class Generator(nn.Module):
    """Generator: maps user_id + noise to item logits"""
    def __init__(self, num_users, num_items, embed_dim=32, noise_dim=16, hidden=128):
        super().__init__()
        self.num_items = num_items
        self.noise_dim = noise_dim
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + noise_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_items)
        )

    def forward(self, user_ids):
        b = user_ids.size(0)
        u = self.user_emb(user_ids)
        z = torch.randn(b, self.noise_dim, device=u.device)
        x = torch.cat([u, z], dim=1)
        logits = self.fc(x)
        return logits

class Discriminator(nn.Module):
    """Discriminator: classifies (user, item) pairs as real or fake"""
    def __init__(self, num_users, num_items, embed_dim=32, hidden=128):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, user_ids, item_ids):
        u = self.user_emb(user_ids)
        i = self.item_emb(item_ids)
        x = torch.cat([u, i], dim=1)
        return self.fc(x)

# ----------------------------
# Training Helpers
# ----------------------------
def sample_fake_items_from_logits(logits, strategy="multinomial"):
    """Sample fake items from generator logits"""
    if strategy == "argmax":
        return torch.argmax(logits, dim=1)
    probs = torch.softmax(logits, dim=1)
    return torch.multinomial(probs, num_samples=1).squeeze(1)

@torch.no_grad()
def recommend_topk(G, user_id, user_pos_set=None, k=10):
    """Generate top-k recommendations for a user"""
    G.eval()
    u = torch.tensor([user_id], dtype=torch.long, device=device)
    logits = G(u).squeeze(0)
    scores = logits.detach().cpu().numpy()

    if user_pos_set is not None:
        for seen_i in user_pos_set:
            scores[seen_i] = -1e9

    topk = np.argsort(-scores)[:k].tolist()
    topk_scores = scores[topk]
    return topk, topk_scores

# ----------------------------
# Session State Initialization
# ----------------------------
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'G' not in st.session_state:
    st.session_state.G = None
if 'D' not in st.session_state:
    st.session_state.D = None
if 'user_pos' not in st.session_state:
    st.session_state.user_pos = None
if 'loss_history' not in st.session_state:
    st.session_state.loss_history = {'epoch': [], 'loss_D': [], 'loss_G': []}
if 'config' not in st.session_state:
    st.session_state.config = {}

# ----------------------------
# Sidebar - Configuration
# ----------------------------
st.sidebar.markdown("## ⚙️ Configuration")

st.sidebar.markdown("### 📊 Data Settings")
num_users = st.sidebar.slider("Number of Users", 10, 200, 50)
num_items = st.sidebar.slider("Number of Items", 50, 500, 200)
positives_per_user = st.sidebar.slider("Positives per User", 5, 30, 12)

st.sidebar.markdown("### 🧠 Model Settings")
embed_dim = st.sidebar.slider("Embedding Dimension", 16, 128, 32)
noise_dim = st.sidebar.slider("Noise Dimension", 8, 64, 16)
hidden_dim = st.sidebar.slider("Hidden Dimension", 64, 256, 128)

st.sidebar.markdown("### 🏋️ Training Settings")
batch_size = st.sidebar.select_slider("Batch Size", options=[32, 64, 128, 256, 512], value=256)
epochs = st.sidebar.slider("Epochs", 5, 50, 10)
learning_rate = st.sidebar.select_slider("Learning Rate", 
    options=[1e-4, 2e-4, 5e-4, 1e-3, 2e-3], value=2e-4,
    format_func=lambda x: f"{x:.0e}")

# ----------------------------
# Main Content
# ----------------------------
st.markdown('<p class="main-header">🎯 CGAN Recommendation System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">A GAN-based approach to generate personalized recommendations</p>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Overview", "🏋️ Training", "🎯 Recommendations", "📈 Analytics"])

# ----------------------------
# Tab 1: Overview
# ----------------------------
with tab1:
    st.markdown("### How CGAN Recommender Works")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🔄 Generator (G)
        - Takes user ID and random noise as input
        - Outputs probability scores over all items
        - Goal: Generate items that look "real" to fool the discriminator
        
        ```
        Input: user_id + noise
        Output: item_logits (num_items)
        ```
        """)
        
    with col2:
        st.markdown("""
        #### 🔍 Discriminator (D)
        - Takes (user, item) pairs as input
        - Outputs probability that the pair is real
        - Goal: Distinguish real interactions from generated ones
        
        ```
        Input: (user_id, item_id)
        Output: P(real | user, item)
        ```
        """)
    
    st.markdown("---")
    
    st.markdown("### 📊 Current Configuration")
    
    config_col1, config_col2, config_col3 = st.columns(3)
    
    with config_col1:
        st.metric("Users", num_users)
        st.metric("Items", num_items)
    
    with config_col2:
        st.metric("Embedding Dim", embed_dim)
        st.metric("Noise Dim", noise_dim)
    
    with config_col3:
        st.metric("Batch Size", batch_size)
        st.metric("Epochs", epochs)
    
    st.markdown("---")
    st.info("💡 **Tip:** Configure settings in the sidebar, then go to the Training tab to train the model!")

# ----------------------------
# Tab 2: Training
# ----------------------------
with tab2:
    st.markdown("### 🏋️ Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            # Reset loss history
            st.session_state.loss_history = {'epoch': [], 'loss_D': [], 'loss_G': []}
            
            # Generate data
            with st.spinner("Generating dummy interactions..."):
                st.session_state.user_pos = make_dummy_interactions(num_users, num_items, positives_per_user)
                ds = ImplicitPairDataset(st.session_state.user_pos)
                dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
            
            # Initialize models
            st.session_state.G = Generator(num_users, num_items, embed_dim, noise_dim, hidden_dim).to(device)
            st.session_state.D = Discriminator(num_users, num_items, embed_dim, hidden_dim).to(device)
            
            bce = nn.BCELoss()
            opt_G = torch.optim.Adam(st.session_state.G.parameters(), lr=learning_rate)
            opt_D = torch.optim.Adam(st.session_state.D.parameters(), lr=learning_rate)
            
            # Training UI elements
            progress_bar = st.progress(0)
            status_text = st.empty()
            metrics_placeholder = st.empty()
            chart_placeholder = st.empty()
            
            # Training loop
            for epoch in range(1, epochs + 1):
                st.session_state.G.train()
                st.session_state.D.train()
                lossD_sum, lossG_sum, n = 0.0, 0.0, 0
                
                for u, i_real, y_real in dl:
                    u = u.to(device)
                    i_real = i_real.to(device)
                    y_real = y_real.view(-1, 1).to(device)
                    
                    # Train Discriminator
                    opt_D.zero_grad()
                    pred_real = st.session_state.D(u, i_real)
                    loss_real = bce(pred_real, y_real)
                    
                    fake_logits = st.session_state.G(u)
                    i_fake = sample_fake_items_from_logits(fake_logits)
                    pred_fake = st.session_state.D(u, i_fake.detach())
                    y_fake = torch.zeros_like(pred_fake)
                    loss_fake = bce(pred_fake, y_fake)
                    
                    loss_D = loss_real + loss_fake
                    loss_D.backward()
                    opt_D.step()
                    
                    # Train Generator
                    opt_G.zero_grad()
                    fake_logits = st.session_state.G(u)
                    i_fake = sample_fake_items_from_logits(fake_logits)
                    pred = st.session_state.D(u, i_fake)
                    loss_G = bce(pred, torch.ones_like(pred))
                    loss_G.backward()
                    opt_G.step()
                    
                    lossD_sum += loss_D.item()
                    lossG_sum += loss_G.item()
                    n += 1
                
                # Update progress
                progress = epoch / epochs
                progress_bar.progress(progress)
                
                avg_loss_D = lossD_sum / n
                avg_loss_G = lossG_sum / n
                
                st.session_state.loss_history['epoch'].append(epoch)
                st.session_state.loss_history['loss_D'].append(avg_loss_D)
                st.session_state.loss_history['loss_G'].append(avg_loss_G)
                
                status_text.text(f"Epoch {epoch}/{epochs} | Loss D: {avg_loss_D:.4f} | Loss G: {avg_loss_G:.4f}")
                
                # Update metrics
                with metrics_placeholder.container():
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Epoch", f"{epoch}/{epochs}")
                    m2.metric("Discriminator Loss", f"{avg_loss_D:.4f}")
                    m3.metric("Generator Loss", f"{avg_loss_G:.4f}")
                
                # Update chart
                df = pd.DataFrame(st.session_state.loss_history)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df['epoch'], y=df['loss_D'], name='Discriminator Loss', line=dict(color='#FF6B6B')))
                fig.add_trace(go.Scatter(x=df['epoch'], y=df['loss_G'], name='Generator Loss', line=dict(color='#4ECDC4')))
                fig.update_layout(
                    title='Training Progress',
                    xaxis_title='Epoch',
                    yaxis_title='Loss',
                    template='plotly_white',
                    height=300
                )
                chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            st.session_state.trained = True
            st.session_state.config = {
                'num_users': num_users,
                'num_items': num_items,
                'embed_dim': embed_dim,
                'noise_dim': noise_dim
            }
            st.success("✅ Training completed successfully!")
            st.balloons()
    
    with col2:
        st.markdown("#### Training Status")
        if st.session_state.trained:
            st.success("Model is trained! ✅")
        else:
            st.warning("Model not trained yet")
    
    # Show loss history if trained
    if st.session_state.trained and st.session_state.loss_history['epoch']:
        st.markdown("### 📈 Training History")
        df = pd.DataFrame(st.session_state.loss_history)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['epoch'], y=df['loss_D'], name='Discriminator Loss', 
                                  line=dict(color='#FF6B6B', width=2)))
        fig.add_trace(go.Scatter(x=df['epoch'], y=df['loss_G'], name='Generator Loss', 
                                  line=dict(color='#4ECDC4', width=2)))
        fig.update_layout(
            xaxis_title='Epoch',
            yaxis_title='Loss',
            template='plotly_white',
            height=400,
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# Tab 3: Recommendations
# ----------------------------
with tab3:
    st.markdown("### 🎯 Get Recommendations")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first in the Training tab!")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_user = st.selectbox(
                "Select User ID",
                options=list(range(st.session_state.config['num_users'])),
                index=0
            )
            
            top_k = st.slider("Number of Recommendations", 1, 20, 10)
            
            filter_seen = st.checkbox("Filter already seen items", value=True)
            
            get_recs = st.button("🎲 Get Recommendations", type="primary", use_container_width=True)
        
        with col2:
            if get_recs:
                user_pos_set = st.session_state.user_pos[selected_user] if filter_seen else None
                
                with st.spinner("Generating recommendations..."):
                    recs, scores = recommend_topk(
                        st.session_state.G, 
                        selected_user, 
                        user_pos_set, 
                        top_k
                    )
                
                st.markdown(f"#### 📋 Top {top_k} Recommendations for User {selected_user}")
                
                # Show as a nice table
                rec_df = pd.DataFrame({
                    'Rank': range(1, len(recs) + 1),
                    'Item ID': recs,
                    'Score': scores
                })
                
                # Normalize scores for display
                rec_df['Confidence'] = (rec_df['Score'] - rec_df['Score'].min()) / (rec_df['Score'].max() - rec_df['Score'].min() + 1e-8)
                
                # Display
                for idx, row in rec_df.iterrows():
                    col_rank, col_item, col_bar = st.columns([1, 2, 4])
                    with col_rank:
                        st.write(f"**#{int(row['Rank'])}**")
                    with col_item:
                        st.write(f"Item {int(row['Item ID'])}")
                    with col_bar:
                        st.progress(float(row['Confidence']))
                
                # Visualize as bar chart
                fig = px.bar(
                    rec_df, 
                    x='Item ID', 
                    y='Score',
                    title=f'Recommendation Scores for User {selected_user}',
                    color='Score',
                    color_continuous_scale='Blues'
                )
                fig.update_layout(template='plotly_white', height=350)
                st.plotly_chart(fig, use_container_width=True)
                
                # Show user's history
                st.markdown("---")
                st.markdown(f"#### 📚 User {selected_user}'s Interaction History")
                st.write(f"Items already interacted with: {sorted(list(st.session_state.user_pos[selected_user]))}")

# ----------------------------
# Tab 4: Analytics
# ----------------------------
with tab4:
    st.markdown("### 📈 Model Analytics")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first to see analytics!")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### User Interaction Distribution")
            user_interactions = [len(items) for items in st.session_state.user_pos.values()]
            fig = px.histogram(
                x=user_interactions, 
                nbins=20,
                title="Items per User",
                labels={'x': 'Number of Items', 'y': 'Number of Users'}
            )
            fig.update_layout(template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### Item Popularity")
            item_counts = {}
            for items in st.session_state.user_pos.values():
                for item in items:
                    item_counts[item] = item_counts.get(item, 0) + 1
            
            fig = px.histogram(
                x=list(item_counts.values()),
                nbins=20,
                title="Users per Item",
                labels={'x': 'Number of Users', 'y': 'Number of Items'}
            )
            fig.update_layout(template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
        
        # Model statistics
        st.markdown("---")
        st.markdown("#### 🔢 Model Statistics")
        
        stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
        
        with stat_col1:
            g_params = sum(p.numel() for p in st.session_state.G.parameters())
            st.metric("Generator Parameters", f"{g_params:,}")
        
        with stat_col2:
            d_params = sum(p.numel() for p in st.session_state.D.parameters())
            st.metric("Discriminator Parameters", f"{d_params:,}")
        
        with stat_col3:
            total_interactions = sum(len(items) for items in st.session_state.user_pos.values())
            st.metric("Total Interactions", f"{total_interactions:,}")
        
        with stat_col4:
            sparsity = 1 - (total_interactions / (st.session_state.config['num_users'] * st.session_state.config['num_items']))
            st.metric("Data Sparsity", f"{sparsity:.2%}")
        
        # Compare recommendations across users
        st.markdown("---")
        st.markdown("#### 🔄 Cross-User Recommendation Comparison")
        
        compare_users = st.multiselect(
            "Select users to compare",
            options=list(range(st.session_state.config['num_users'])),
            default=[0, 1, 2] if st.session_state.config['num_users'] > 2 else [0]
        )
        
        if compare_users:
            comparison_data = []
            for user in compare_users:
                recs, scores = recommend_topk(st.session_state.G, user, st.session_state.user_pos[user], 10)
                for rank, (item, score) in enumerate(zip(recs, scores), 1):
                    comparison_data.append({
                        'User': f'User {user}',
                        'Item': item,
                        'Score': score,
                        'Rank': rank
                    })
            
            comp_df = pd.DataFrame(comparison_data)
            
            fig = px.scatter(
                comp_df,
                x='Rank',
                y='Score',
                color='User',
                hover_data=['Item'],
                title='Recommendation Scores by Rank'
            )
            fig.update_layout(template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.8rem;'>
        CGAN Recommendation System | Built with Streamlit & PyTorch
    </div>
    """, 
    unsafe_allow_html=True
)

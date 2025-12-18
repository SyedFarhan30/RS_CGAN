import streamlit as st
import torch
import numpy as np

from cgan_rs_dummy import Generator, make_dummy_interactions, recommend_topk

# ----------------------------
# Config
# ----------------------------
NUM_USERS = 50
NUM_ITEMS = 200
DEVICE = "cpu"

st.set_page_config(page_title="CGAN Recommender", layout="centered")
st.title("🎯 CGAN Recommendation System")

# ----------------------------
# Load data (dummy)
# ----------------------------
@st.cache_data
def load_data():
    return make_dummy_interactions(NUM_USERS, NUM_ITEMS, positives_per_user=12)

user_pos = load_data()

# ----------------------------
# Load model
# ----------------------------
@st.cache_resource
def load_model():
    G = Generator(NUM_USERS, NUM_ITEMS)
    G.eval()
    return G

G = load_model()

# ----------------------------
# UI
# ----------------------------
user_id = st.selectbox("Select User ID", list(range(NUM_USERS)))
k = st.slider("Top-K Recommendations", 1, 20, 10)

if st.button("Recommend"):
    recs = recommend_topk(G, user_id, user_pos[user_id], k)
    st.success("Recommended Item IDs")
    st.write(recs)

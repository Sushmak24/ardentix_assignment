import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
import time

# Page configuration
st.set_page_config(
    page_title="Spam Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS for modern styling
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .content-box {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        margin: 1rem 0;
    }
    .title {
        color: #ffffff;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    .subtitle {
        color: #f0f0f0;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stats-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .result-safe {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 2rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        animation: slideIn 0.5s ease-out;
    }
    .result-spam {
        background: linear-gradient(135deg, #ee0979 0%, #ff6a00 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 2rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        animation: slideIn 0.5s ease-out;
    }
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #667eea;
        font-size: 1.1rem;
    }
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
        padding: 0.75rem 3rem;
        border-radius: 50px;
        border: none;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.2s;
        width: 100%;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    .feature-item {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Load resources
@st.cache_resource
def load_model():
    model = pickle.load(open('spam_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    return model, vectorizer

model, vectorizer = load_model()

# Header
st.markdown('<h1 class="title">🛡️ AI Spam Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Protect yourself from unwanted messages with advanced machine learning</p>', unsafe_allow_html=True)

# Main content - centered
col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    
    st.markdown("### 📝 Enter Your Message")
    input_text = st.text_area(
        "Message Input",
        height=250,
        placeholder="Paste your message here to check if it's spam...",
        label_visibility="collapsed"
    )
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    if st.button("🔍 Analyze Message"):
        if input_text.strip():
            # Show loading animation
            with st.spinner('🔄 Analyzing message...'):
                time.sleep(0.5)  # Brief delay for effect
                
                # Preprocess
                text_processed = input_text.lower()
                
                # Vectorize
                text_vectorized = vectorizer.transform([text_processed])
                
                # Predict
                prediction = model.predict(text_vectorized)[0]
                
                # Display result with animation
                if prediction == 1:
                    st.markdown("""
                        <div class="result-spam">
                            <h2>⚠️ SPAM DETECTED!</h2>
                            <p>This message appears to be spam. Be cautious!</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.balloons()
                else:
                    st.markdown("""
                        <div class="result-safe">
                            <h2>✅ SAFE MESSAGE</h2>
                            <p>This message appears to be legitimate (Ham)</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.snow()
        else:
            st.warning("⚠️ Please enter a message to analyze")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center; color: white; padding: 1rem;">
        <p style="font-size: 0.9rem;">Powered by Machine Learning • Built with Streamlit</p>
    </div>
""", unsafe_allow_html=True)
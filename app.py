import streamlit as st
import os
import time
import re
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pipeline.orchestrator import PipelineOrchestrator
from reports.report_generator import ReportGenerator
from pipeline.models import get_model_manager

# Set up page config
st.set_page_config(
    page_title="IntelliCap AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize pipeline orchestrator
# Cache it in session_state to avoid recreating connections on each rerun
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = PipelineOrchestrator()

orchestrator = st.session_state.orchestrator

# Inject Custom CSS for visual excellence
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif !important;
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Header Gradient Text */
    .header-title {
        background: linear-gradient(135deg, #38bdf8 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphic cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        margin-bottom: 15px;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.25);
        box-shadow: 0 12px 40px 0 rgba(56, 189, 248, 0.08);
    }
    
    /* Dynamic Hover buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #7c3aed 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        transform: scale(1.03);
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.4);
        color: white;
    }
    
    /* Custom Badge colors */
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
        text-transform: uppercase;
    }
    .badge-agriculture { background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-medical { background-color: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-food { background-color: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-fashion { background-color: rgba(236, 72, 153, 0.15); color: #ec4899; border: 1px solid rgba(236, 72, 153, 0.3); }
    .badge-satellite { background-color: rgba(99, 102, 241, 0.15); color: #6366f1; border: 1px solid rgba(99, 102, 241, 0.3); }
    .badge-industrial { background-color: rgba(14, 165, 233, 0.15); color: #0ea5e9; border: 1px solid rgba(14, 165, 233, 0.3); }
    .badge-general-unknown { background-color: rgba(107, 114, 128, 0.15); color: #9ca3af; border: 1px solid rgba(107, 114, 128, 0.3); }
    
    /* Text inputs */
    input {
        background-color: #1e293b !important;
        color: white !important;
        border-color: rgba(255,255,255,0.1) !important;
    }
</style>
""", unsafe_allow_html=True)


# Domain class helper for colors
def get_domain_badge(domain):
    class_name = domain.lower().replace("/", "-")
    return f'<span class="badge badge-{class_name}">{domain}</span>'


# Sidebar setup
with st.sidebar:
    st.image("https://img.icons8.com/gradient/100/artificial-intelligence.png", width=64)
    st.markdown("<h2 style='margin-top: 0;'>IntelliCap AI</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Page Navigation
    page = st.selectbox(
        "Navigate",
        ["🏠 Upload & Process", "🔍 Semantic Search", "📊 Analytics Dashboard", "⚔️ Image Comparison"]
    )
    
    st.markdown("---")
    # Mode selection
    demo_mode = st.toggle("Enable Demo Mode (Mock Models)", value=False, 
                          help="Runs fast lightweight heuristics instead of downloading full 1.5GB models. Recommended for CPU or low-resource testing.")
    
    # Warm up models if Real Mode is active and not loaded yet
    if not demo_mode:
        if st.button("Download/Load Real AI Models", help="Prefetches CLIP, BLIP and Sentence Transformer weights"):
            with st.spinner("Downloading/Loading models (may take 2-4 minutes)..."):
                try:
                    # Initialize model manager to warm up
                    model_mgr = get_model_manager(demo_mode=False)
                    # We can pass a progress callback
                    status_text = st.empty()
                    def cb(text):
                        status_text.text(text)
                    model_mgr.load_all(progress_callback=cb)
                    st.success("All models loaded successfully!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error loading models: {e}")
                    
    st.markdown("---")
    if st.button("Reset Database", type="secondary", help="Clears SQLite, ChromaDB, and uploaded files"):
        try:
            orchestrator.clear_all()
            st.success("Successfully reset database!")
            st.rerun()
        except Exception as e:
            st.error(f"Error resetting: {e}")
            
    st.markdown("---")
    st.caption("IntelliCap AI Platform v1.1 • Powered by CLIP & BLIP")


# Main Page Routing
if page == "🏠 Upload & Process":
    st.markdown('<div class="header-title">IntelliCap AI Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Multi-Domain Batch Image Captioning and Semantic Storage</div>', unsafe_allow_html=True)
    
    # Upload interface
    uploaded_files = st.file_uploader(
        "Upload images to ingest into the pipeline", 
        type=["png", "jpg", "jpeg", "webp"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.markdown(f"### Queue ready: {len(uploaded_files)} image(s) selected")
        if st.button("Execute Pipeline", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            success_count = 0
            fail_count = 0
            
            # Start queue
            records_created = []
            
            for idx, uploaded_file in enumerate(uploaded_files):
                file_name = uploaded_file.name
                file_bytes = uploaded_file.read()
                
                status_text.text(f"Processing ({idx+1}/{len(uploaded_files)}): {file_name}...")
                
                try:
                    record = orchestrator.process_single_image(
                        file_bytes=file_bytes,
                        filename=file_name,
                        demo_mode=demo_mode
                    )
                    records_created.append(record)
                    success_count += 1
                except Exception as e:
                    fail_count += 1
                    st.error(f"Failed to process {file_name}: {e}")
                    
                progress_bar.progress((idx + 1) / len(uploaded_files))
                
            status_text.text(f"Processing complete! Successfully processed: {success_count}, Failed: {fail_count}")
            st.balloons()
            
            # Show brief summary of newly processed images
            if records_created:
                st.markdown("### Processed Results")
                for rec in records_created:
                    with st.container():
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            if os.path.exists(rec['file_path']):
                                st.image(rec['file_path'], use_container_width=True)
                        with col2:
                            st.markdown(f"**Filename:** `{rec['filename']}`")
                            st.markdown(f"**Domain:** {get_domain_badge(rec['domain'])} (Confidence: {rec['domain_confidence']:.1%})")
                            st.markdown(f"**Caption:** *\"{rec['caption']}\"*")
                            st.markdown(f"**Details:** Size: {rec['file_size_kb']:.1f} KB | Resolution: {rec['resolution']} | Time: {rec['processing_time_ms']:.0f} ms")
                        st.markdown("---")
                        
    # Display archive history
    st.markdown("### Image History Archive")
    all_images = orchestrator.db.get_all_images()
    
    if not all_images:
        st.info("The database is currently empty. Upload images above to populate the history.")
    else:
        st.markdown(f"Total images in archive: **{len(all_images)}**")
        
        # Download CSV option
        csv_data = ReportGenerator.generate_csv_data(all_images)
        if csv_data:
            st.download_button(
                label="📥 Download Data CSV",
                data=csv_data,
                file_name="intellicap_image_archive.csv",
                mime="text/csv"
            )
            
        # Grid layout of database
        cols = st.columns(4)
        for i, rec in enumerate(all_images):
            col = cols[i % 4]
            with col:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                if os.path.exists(rec['file_path']):
                    st.image(rec['file_path'], use_container_width=True)
                else:
                    st.warning("Image file missing")
                    
                st.markdown(f"**{rec['filename'][:20]}...**" if len(rec['filename']) > 20 else f"**{rec['filename']}**")
                st.markdown(f"Domain: {get_domain_badge(rec['domain'])}")
                st.markdown(f"*{rec['caption']}*")
                st.caption(f"Time: {rec['processing_time_ms']:.0f} ms")
                st.markdown('</div>', unsafe_allow_html=True)


elif page == "🔍 Semantic Search":
    st.markdown('<div class="header-title">AI Semantic Search</div>', unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Search images by description and concept meaning, not just exact keywords</div>', unsafe_allow_html=True)
    
    # Check if there is data
    count = orchestrator.chroma.get_count()
    if count == 0:
        st.warning("No images have been indexed yet. Please upload and process images first.")
    else:
        st.caption(f"Vector collection size: {count} indexed caption embeddings")
        query_text = st.text_input("Enter your semantic search query (e.g. 'damaged crops', 'tasty meal', 'satellite terrain'):")
        
        if query_text:
            with st.spinner("Generating query embedding & searching vector space..."):
                # Get embedding for search query
                model_mgr = get_model_manager(demo_mode)
                query_emb = model_mgr.get_text_embedding(query_text)
                
                # Query ChromaDB
                hits = orchestrator.chroma.search_similar_images(query_emb, top_k=8)
                
                if not hits:
                    st.info("No matching images found.")
                else:
                    st.markdown(f"Found **{len(hits)}** matching results:")
                    
                    # Fetch SQLite records for these hits
                    image_ids = [hit[0] for hit in hits]
                    records = orchestrator.db.get_images_by_ids(image_ids)
                    
                    # Sort records based on hits order
                    records_map = {rec['id']: rec for rec in records}
                    
                    # Display results in a rich list/grid
                    for image_id, similarity in hits:
                        rec = records_map.get(image_id)
                        if not rec:
                            continue
                            
                        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            if os.path.exists(rec['file_path']):
                                st.image(rec['file_path'], use_container_width=True)
                        with col2:
                            # Render similarity score as progress bar
                            st.markdown(f"**Semantic Relevance Match:** **{similarity:.1%}**")
                            st.progress(max(0.0, min(1.0, similarity)))
                            st.markdown(f"**Filename:** `{rec['filename']}`")
                            st.markdown(f"**Domain:** {get_domain_badge(rec['domain'])} (CLIP confidence: {rec['domain_confidence']:.1%})")
                            st.markdown(f"**Caption:** *\"{rec['caption']}\"*")
                            st.caption(f"Resolution: {rec['resolution']} | File size: {rec['file_size_kb']:.1f} KB | Timestamp: {rec['timestamp']}")
                        st.markdown('</div>', unsafe_allow_html=True)


elif page == "📊 Analytics Dashboard":
    st.markdown('<div class="header-title">Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Performance metrics and domain statistics for ingested collections</div>', unsafe_allow_html=True)
    
    all_images = orchestrator.db.get_all_images()
    
    if not all_images:
        st.warning("No data available for analytics. Upload and process images to populate the dashboard.")
    else:
        df = pd.DataFrame(all_images)
        
        # 1. Metric Cards
        total_images = len(df)
        avg_processing_time = df['processing_time_ms'].mean()
        avg_confidence = df['domain_confidence'].mean()
        total_size_mb = df['file_size_kb'].sum() / 1024.0
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Images Processed", f"{total_images}")
        with col2:
            st.metric("Avg Processing Speed", f"{avg_processing_time:.0f} ms")
        with col3:
            st.metric("Avg Domain Confidence", f"{avg_confidence:.1%}")
        with col4:
            st.metric("Total Storage Footprint", f"{total_size_mb:.1f} MB")
            
        st.markdown("---")
        
        # 2. Charts Row 1
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            st.markdown("#### Domain Distribution")
            domain_counts = df['domain'].value_counts().reset_index()
            domain_counts.columns = ['Domain', 'Count']
            
            fig1 = px.pie(
                domain_counts, 
                values='Count', 
                names='Domain', 
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig1.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                margin=dict(t=10, b=10, l=10, r=10)
            )
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_c2:
            st.markdown("#### Pipeline Performance Breakdown")
            # Histogram of processing speed
            fig2 = px.histogram(
                df, 
                x="processing_time_ms", 
                nbins=20,
                labels={"processing_time_ms": "Processing Time (ms)"},
                color_discrete_sequence=['#a855f7']
            )
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                xaxis_title="Processing Time (ms)",
                yaxis_title="Image Count"
            )
            st.plotly_chart(fig2, use_container_width=True)
            
        st.markdown("---")
        
        # 3. Charts Row 2
        col_c3, col_c4 = st.columns(2)
        
        with col_c3:
            st.markdown("#### CLIP Confidence Distribution")
            fig3 = px.box(
                df,
                y="domain_confidence",
                x="domain",
                color="domain",
                labels={"domain_confidence": "Classification Confidence", "domain": "Domain"},
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig3.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9'
            )
            st.plotly_chart(fig3, use_container_width=True)
            
        with col_c4:
            st.markdown("#### Caption Length vs. Image Size")
            df['caption_length'] = df['caption'].apply(len)
            fig4 = px.scatter(
                df,
                x="file_size_kb",
                y="caption_length",
                color="domain",
                hover_data=["filename"],
                labels={"file_size_kb": "File Size (KB)", "caption_length": "Caption Length (chars)"},
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig4.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9'
            )
            st.plotly_chart(fig4, use_container_width=True)


elif page == "⚔️ Image Comparison":
    st.markdown('<div class="header-title">Image Comparison Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Compare two images side-by-side to analyze domain routing, generated captions, visual similarity, and shared keywords</div>', unsafe_allow_html=True)
    
    col_upload_a, col_upload_b = st.columns(2)
    
    with col_upload_a:
        st.markdown("### Image A")
        uploaded_a = st.file_uploader("Upload Image A:", type=["png", "jpg", "jpeg", "webp"], key="upload_comp_a")
        
    with col_upload_b:
        st.markdown("### Image B")
        uploaded_b = st.file_uploader("Upload Image B:", type=["png", "jpg", "jpeg", "webp"], key="upload_comp_b")
        
    if uploaded_a and uploaded_b:
        if st.button("Run Comparison Analysis", use_container_width=True):
            with st.spinner("Analyzing and comparing images..."):
                try:
                    # Open both images
                    import io
                    img_a = Image.open(io.BytesIO(uploaded_a.read()))
                    img_b = Image.open(io.BytesIO(uploaded_b.read()))
                    
                    # Convert to RGB
                    if img_a.mode != "RGB": img_a = img_a.convert("RGB")
                    if img_b.mode != "RGB": img_b = img_b.convert("RGB")
                    
                    # Get model manager
                    model_mgr = get_model_manager(demo_mode)
                    
                    # 1. CLIP Domain detection
                    domain_a, conf_a = model_mgr.predict_domain(img_a, uploaded_a.name)
                    domain_b, conf_b = model_mgr.predict_domain(img_b, uploaded_b.name)
                    
                    # 2. BLIP captioning
                    caption_a = model_mgr.generate_caption(img_a, uploaded_a.name, domain_a)
                    caption_b = model_mgr.generate_caption(img_b, uploaded_b.name, domain_b)
                    
                    # 3. Visual Similarity using CLIP features
                    similarity = model_mgr.get_image_similarity(img_a, img_b)
                    similarity_pct = max(0.0, min(1.0, similarity))
                    
                    # 4. Keywords overlap
                    def clean_and_extract_words(text):
                        words = re.sub(r'[^\w\s]', '', text.lower()).split()
                        stop_words = {
                            'a', 'an', 'the', 'is', 'in', 'on', 'with', 'showing', 'of', 'for', 
                            'and', 'at', 'by', 'to', 'from', 'symptoms', 'under', 'closeup', 
                            'view', 'photo', 'photograph', 'image', 'picture', 'showing', 'signs'
                        }
                        return set(w for w in words if w not in stop_words and len(w) > 2)
                        
                    words_a = clean_and_extract_words(caption_a)
                    words_b = clean_and_extract_words(caption_b)
                    common_kws = list(words_a.intersection(words_b))
                    
                    # Display Results
                    st.markdown("---")
                    
                    # 1. Visual Similarity Progress Bar
                    st.markdown(f"<h3 style='text-align: center;'>Visual Cosine Similarity: {similarity_pct:.1%}</h3>", unsafe_allow_html=True)
                    st.progress(similarity_pct)
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # 2. Side-by-side presentation
                    col_res_a, col_res_b = st.columns(2)
                    
                    with col_res_a:
                        st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
                        st.image(img_a, caption="Image A", use_container_width=True)
                        st.markdown(f"**Filename:** `{uploaded_a.name}`")
                        st.markdown(f"**Domain:** {get_domain_badge(domain_a)} (Confidence: {conf_a:.1%})")
                        st.markdown(f"**Generated Caption:** *\"{caption_a}\"*")
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                    with col_res_b:
                        st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
                        st.image(img_b, caption="Image B", use_container_width=True)
                        st.markdown(f"**Filename:** `{uploaded_b.name}`")
                        st.markdown(f"**Domain:** {get_domain_badge(domain_b)} (Confidence: {conf_b:.1%})")
                        st.markdown(f"**Generated Caption:** *\"{caption_b}\"*")
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                    st.markdown("---")
                    
                    # 3. Keywords overlap display
                    st.markdown("### Common Concept Keywords")
                    if not common_kws:
                        st.info("No overlapping semantic keywords found in the generated captions.")
                    else:
                        badge_html = ""
                        for kw in common_kws:
                            badge_html += f'<span class="badge" style="background-color: rgba(124, 58, 237, 0.15); color: #c084fc; border: 1px solid rgba(124, 58, 237, 0.3); font-size: 0.95rem; padding: 6px 12px; border-radius: 20px;">{kw}</span> '
                        st.markdown(badge_html, unsafe_allow_html=True)
                        
                except Exception as e:
                    st.error(f"Error executing comparison: {e}")
    else:
        st.info("Upload two images above to perform a side-by-side comparative AI analysis.")

import os
import sys
import numpy as np
from PIL import Image

# Add root folder to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_manager import DBManager
from database.chroma_manager import ChromaManager
from pipeline.orchestrator import PipelineOrchestrator
from pipeline.models import get_model_manager

def run_tests():
    print("--- Running IntelliCap AI Pipeline Verification ---")
    
    # 1. Test database manager
    print("1. Initializing SQLite Database...")
    db = DBManager(db_path="data/test_database.sqlite")
    db.clear_all_data()
    print("SQLite Database Initialized and Cleared.")
    
    # 2. Test ChromaDB manager
    print("\n2. Initializing ChromaDB persistence...")
    chroma = ChromaManager(persist_dir="data/test_chromadb")
    chroma.clear_all_embeddings()
    print(f"ChromaDB persistent collection count: {chroma.get_count()}")
    
    # 3. Test Orchestrator in Demo Mode
    print("\n3. Testing Pipeline Orchestrator in Demo Mode...")
    orchestrator = PipelineOrchestrator(
        db_path="data/test_database.sqlite", 
        chroma_dir="data/test_chromadb", 
        uploads_dir="data/test_uploads"
    )
    
    # Create a dummy image
    img = Image.new('RGB', (100, 100), color = 'green')
    import io
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_bytes = img_byte_arr.getvalue()
    
    filename = "test_agriculture_leaf.png"
    
    print(f"Processing dummy image: {filename}...")
    record = orchestrator.process_single_image(img_bytes, filename, demo_mode=True)
    
    print("\nSaved Metadata Record:")
    for k, v in record.items():
        print(f"  {k}: {v}")
        
    assert record["domain"] == "Agriculture", f"Expected Agriculture domain, got {record['domain']}"
    assert db.get_image_by_id(record["id"]) is not None, "Metadata not found in SQLite"
    assert chroma.get_count() == 1, f"Expected 1 item in ChromaDB, got {chroma.get_count()}"
    
    # 4. Test Semantic Search
    print("\n4. Testing Semantic Search...")
    model_mgr = get_model_manager(demo_mode=True)
    query_text = "green crops"
    query_emb = model_mgr.get_text_embedding(query_text)
    hits = chroma.search_similar_images(query_emb, top_k=5)
    
    print(f"Search query: '{query_text}'")
    print(f"Search hits: {hits}")
    assert len(hits) == 1, "Expected 1 search hit"
    assert hits[0][0] == record["id"], f"Expected image ID {record['id']}, got {hits[0][0]}"
    
    # 5. Test Image Comparison
    print("\n5. Testing Image Comparison Similarity...")
    img_a = Image.new('RGB', (100, 100), color = 'white')
    img_b = Image.new('RGB', (100, 100), color = 'white')
    img_c = Image.new('RGB', (100, 100), color = 'black')
    
    sim_ab = model_mgr.get_image_similarity(img_a, img_b)
    sim_ac = model_mgr.get_image_similarity(img_a, img_c)
    
    print(f"Similarity (white vs white): {sim_ab:.3f}")
    print(f"Similarity (white vs black): {sim_ac:.3f}")
    
    assert sim_ab > sim_ac, "White image should be more similar to white than black image"
    
    # Clean up test files
    print("\n6. Cleaning up test data...")
    orchestrator.clear_all()
    
    # Remove files if they exist
    for test_file in ["data/test_database.sqlite"]:
        if os.path.exists(test_file):
            try:
                os.remove(test_file)
            except Exception:
                pass
                
    import shutil
    for test_dir in ["data/test_chromadb", "data/test_uploads"]:
        if os.path.exists(test_dir):
            try:
                shutil.rmtree(test_dir)
            except Exception:
                pass
                
    print("\n--- ALL PIPELINE CHECKS PASSED SUCCESSFULLY ---")

if __name__ == "__main__":
    run_tests()

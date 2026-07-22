import os
import time
from PIL import Image
from datetime import datetime
from pipeline.models import get_model_manager
from database.db_manager import DBManager
from database.chroma_manager import ChromaManager

class PipelineOrchestrator:
    def __init__(self, db_path="data/database.sqlite", chroma_dir="data/chromadb", uploads_dir="data/uploads"):
        self.uploads_dir = uploads_dir
        os.makedirs(self.uploads_dir, exist_ok=True)
        
        # Initialize database and Chroma managers
        self.db = DBManager(db_path)
        self.chroma = ChromaManager(chroma_dir)

    def process_single_image(self, file_bytes, filename, demo_mode=False):
        """Processes a single uploaded image and saves it to local disk and databases.
        
        Args:
            file_bytes: Bytes of the uploaded image file.
            filename: Original filename.
            demo_mode: True to use mock models, False to use real deep learning models.
            
        Returns:
            dict: The saved metadata record from SQLite.
        """
        start_time = time.time()
        
        # 1. Validation & Preprocessing
        try:
            # Wrap in BytesIO
            import io
            image = Image.open(io.BytesIO(file_bytes))
            image.verify()  # Verify image integrity
            
            # Re-open after verify because verify() closes/disables the file pointer
            image = Image.open(io.BytesIO(file_bytes))
            
            # Convert palette/RGBA to RGB
            if image.mode != "RGB":
                image = image.convert("RGB")
        except Exception as e:
            raise ValueError(f"Corrupt or invalid image: {str(e)}")
            
        # Get dimensions and file size
        orig_width, orig_height = image.size
        resolution = f"{orig_width}x{orig_height}"
        file_size_kb = len(file_bytes) / 1024.0
        
        # Resize to max 1024px to conserve GPU/CPU memory and speed up processing
        max_size = 1024
        if orig_width > max_size or orig_height > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
        # 2. Get Model Manager (Mock or Real)
        model_mgr = get_model_manager(demo_mode)
        
        # 3. CLIP Domain Detection
        domain, domain_conf = model_mgr.predict_domain(image, filename)
        
        # 4. BLIP Caption Generation
        caption = model_mgr.generate_caption(image, filename, domain)
        
        # 5. Sentence Transformer embedding
        embedding = model_mgr.get_text_embedding(caption)
        
        # 6. Save image to local uploads directory
        # Generate unique name to avoid collision
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        unique_filename = f"{timestamp_str}_{filename}"
        save_path = os.path.abspath(os.path.join(self.uploads_dir, unique_filename))
        image.save(save_path)
        
        processing_time_ms = (time.time() - start_time) * 1000.0
        
        # 7. Store in SQLite
        # Use relative path or web path so Streamlit can render it easily
        # Let's save the absolute path or relative path from project root
        project_root = os.path.abspath(os.getcwd())
        relative_path = os.path.relpath(save_path, project_root)
        
        image_id = self.db.insert_image_metadata(
            filename=filename,
            file_path=relative_path,
            domain=domain,
            domain_confidence=domain_conf,
            caption=caption,
            processing_time_ms=processing_time_ms,
            file_size_kb=file_size_kb,
            resolution=resolution
        )
        
        # 8. Store in ChromaDB
        self.chroma.add_image_embedding(
            image_id=image_id,
            caption=caption,
            embedding=embedding,
            metadata={"domain": domain, "filename": filename, "file_path": relative_path}
        )
        
        # 9. Return the fully saved metadata
        record = self.db.get_image_by_id(image_id)
        return record

    def clear_all(self):
        """Clears all metadata, embeddings, and uploaded image files."""
        self.db.clear_all_data()
        self.chroma.clear_all_embeddings()
        
        # Remove uploaded files
        if os.path.exists(self.uploads_dir):
            for file in os.listdir(self.uploads_dir):
                file_path = os.path.join(self.uploads_dir, file)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception:
                    pass

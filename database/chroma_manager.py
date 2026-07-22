import chromadb
import os

class ChromaManager:
    def __init__(self, persist_dir="data/chromadb"):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # Initialize Persistent Client
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        
        # Create or retrieve the collection
        # We pass embeddings manually to avoid duplicate model loading in ChromaDB.
        self.collection = self.client.get_or_create_collection(
            name="intellicap_images",
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def add_image_embedding(self, image_id, caption, embedding, metadata=None):
        """Adds a caption embedding to ChromaDB mapped to its SQLite database ID."""
        if metadata is None:
            metadata = {}
        
        # ChromaDB requires IDs to be strings
        str_id = str(image_id)
        
        self.collection.add(
            ids=[str_id],
            embeddings=[embedding],
            documents=[caption],
            metadatas=[metadata]
        )

    def search_similar_images(self, query_embedding, top_k=10):
        """Queries ChromaDB using the query embedding vector and returns a list of (image_id, similarity_score)."""
        # If collection is empty, return empty list
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count())
        )
        
        # Parse output
        hits = []
        if results and 'ids' in results and len(results['ids']) > 0:
            ids = results['ids'][0]
            # ChromaDB returns distances. For cosine space, similarity = 1 - distance
            # Let's check if distances are returned
            distances = results.get('distances', [[]])[0]
            
            for i, doc_id in enumerate(ids):
                # Handle cases where distances are not computed or missing
                dist = distances[i] if i < len(distances) else 0.5
                similarity = 1.0 - dist
                hits.append((int(doc_id), similarity))
                
        return hits

    def delete_image_embedding(self, image_id):
        """Deletes an image's embedding from ChromaDB."""
        self.collection.delete(ids=[str(image_id)])

    def clear_all_embeddings(self):
        """Resets the collection by deleting all entries."""
        # Deleting collection and recreating it is the safest way to clear all
        try:
            self.client.delete_collection(name="intellicap_images")
        except Exception:
            pass  # If it doesn't exist, ignore
        self.collection = self.client.get_or_create_collection(
            name="intellicap_images",
            metadata={"hnsw:space": "cosine"}
        )
        
    def get_count(self):
        """Returns the number of indexed images in the collection."""
        return self.collection.count()

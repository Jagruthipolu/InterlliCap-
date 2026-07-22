import sqlite3
import os
from datetime import datetime

class DBManager:
    def __init__(self, db_path="data/database.sqlite"):
        self.db_path = db_path
        # Ensure directories exist
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return dict-like rows
        return conn

    def init_db(self):
        """Initializes the SQLite database and creates the images table if it doesn't exist."""
        query = """
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            domain TEXT NOT NULL,
            domain_confidence REAL NOT NULL,
            caption TEXT NOT NULL,
            processing_time_ms REAL NOT NULL,
            file_size_kb REAL NOT NULL,
            resolution TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );
        """
        with self._get_connection() as conn:
            conn.execute(query)
            conn.commit()

    def insert_image_metadata(self, filename, file_path, domain, domain_confidence, caption, processing_time_ms, file_size_kb, resolution):
        """Inserts processed image metadata into the database. Returns the auto-generated ID."""
        query = """
        INSERT INTO images (filename, file_path, domain, domain_confidence, caption, processing_time_ms, file_size_kb, resolution, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        timestamp = datetime.now().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, (
                filename,
                file_path,
                domain,
                domain_confidence,
                caption,
                processing_time_ms,
                file_size_kb,
                resolution,
                timestamp
            ))
            conn.commit()
            return cursor.lastrowid

    def get_all_images(self):
        """Retrieves all images ordered by timestamp descending."""
        query = "SELECT * FROM images ORDER BY id DESC"
        with self._get_connection() as conn:
            rows = conn.execute(query).fetchall()
            return [dict(row) for row in rows]

    def get_image_by_id(self, image_id):
        """Retrieves a single image by its database ID."""
        query = "SELECT * FROM images WHERE id = ?"
        with self._get_connection() as conn:
            row = conn.execute(query, (image_id,)).fetchone()
            return dict(row) if row else None

    def get_images_by_ids(self, image_ids):
        """Retrieves multiple images by a list of IDs, maintaining database details."""
        if not image_ids:
            return []
        placeholders = ",".join("?" for _ in image_ids)
        query = f"SELECT * FROM images WHERE id IN ({placeholders})"
        with self._get_connection() as conn:
            rows = conn.execute(query, image_ids).fetchall()
            # Map by ID for quick retrieval
            image_map = {row['id']: dict(row) for row in rows}
            # Return in the order of requested IDs if possible
            return [image_map[img_id] for img_id in image_ids if img_id in image_map]

    def clear_all_data(self):
        """Deletes all records from the images table."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM images;")
            conn.commit()

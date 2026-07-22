import pandas as pd

class ReportGenerator:
    @staticmethod
    def generate_csv_data(image_records):
        """Converts database records into a formatted CSV string.
        
        Args:
            image_records (list): List of dicts returned from SQLite.
            
        Returns:
            str: CSV formatted string or None if records are empty.
        """
        if not image_records:
            return None
            
        df = pd.DataFrame(image_records)
        
        # Rename columns for professional look
        column_mapping = {
            "id": "Image ID",
            "filename": "Filename",
            "file_path": "File Path",
            "domain": "Detected Domain",
            "domain_confidence": "Domain Confidence",
            "caption": "Generated Caption",
            "processing_time_ms": "Processing Time (ms)",
            "file_size_kb": "File Size (KB)",
            "resolution": "Resolution",
            "timestamp": "Timestamp"
        }
        
        # Reorder and rename based on mapping
        df = df.rename(columns=column_mapping)
        
        # Select and order columns
        ordered_cols = [
            "Image ID", "Filename", "Detected Domain", "Domain Confidence", 
            "Generated Caption", "Processing Time (ms)", "File Size (KB)", 
            "Resolution", "Timestamp"
        ]
        
        # Filter only existing columns
        cols_to_use = [col for col in ordered_cols if col in df.columns]
        df = df[cols_to_use]
        
        # Format floating numbers for clean look
        if "Domain Confidence" in df.columns:
            df["Domain Confidence"] = df["Domain Confidence"].map(lambda x: f"{x:.2%}" if isinstance(x, (int, float)) else x)
        if "Processing Time (ms)" in df.columns:
            df["Processing Time (ms)"] = df["Processing Time (ms)"].map(lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else x)
        if "File Size (KB)" in df.columns:
            df["File Size (KB)"] = df["File Size (KB)"].map(lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else x)
            
        return df.to_csv(index=False)

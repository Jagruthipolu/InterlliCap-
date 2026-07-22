import os
import torch
import numpy as np
from PIL import Image
import random
import time

# We will import transformers lazily in load_models to avoid slow import times when not using real models.

class MockModelManager:
    """Mock models fallback for fast UI demo and testing without weight downloads."""
    def __init__(self):
        self.domains = [
            "Agriculture", "Medical", "Food", 
            "Fashion", "Satellite", "Industrial", "General/Unknown"
        ]
        # Match keywords in filenames
        self.rules = {
            "agriculture": ["crop", "plant", "leaf", "field", "farm", "soil", "tomato", "potato", "wheat", "corn", "green", "nature"],
            "medical": ["xray", "mri", "scan", "doctor", "hospital", "patient", "clinical", "heart", "brain", "bone", "medical"],
            "food": ["food", "plate", "dish", "cooking", "pizza", "burger", "pasta", "salad", "fruit", "dinner", "delicious"],
            "fashion": ["fashion", "model", "clothing", "dress", "shirt", "pants", "shoes", "jacket", "wear", "style"],
            "satellite": ["satellite", "aerial", "map", "earth", "view", "terrain", "clouds", "space", "landscape"],
            "industrial": ["industrial", "machinery", "factory", "warehouse", "engine", "gear", "robot", "tool", "manufacturing"]
        }

    def predict_domain(self, image: Image.Image, filename: str):
        filename_lower = filename.lower()
        
        # Rule-based matching on filename
        for domain, keywords in self.rules.items():
            for kw in keywords:
                if kw in filename_lower:
                    return domain.capitalize(), round(random.uniform(0.85, 0.98), 2)
        
        # Color heuristic as backup
        # Resize image to 1x1 to get average color
        img_small = image.resize((1, 1)).convert("RGB")
        r, g, b = img_small.getpixel((0, 0))
        
        # If green is dominant, classify as Agriculture
        if g > r * 1.2 and g > b * 1.2:
            return "Agriculture", round(random.uniform(0.70, 0.88), 2)
        # If image is mostly gray/equal channels, it could be medical scans
        elif abs(r - g) < 10 and abs(g - b) < 10 and (r + g + b) / 3 > 50:
            return "Medical", round(random.uniform(0.60, 0.75), 2)
        
        # Fallback to General
        return "General/Unknown", round(random.uniform(0.50, 0.65), 2)

    def generate_caption(self, image: Image.Image, filename: str, domain: str):
        # Generate a descriptive mock caption based on the domain
        filename_clean = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ")
        
        captions_map = {
            "Agriculture": [
                f"A close-up view of agricultural foliage showing crop details.",
                f"A healthy green crop field under sunlight.",
                f"An inspection of crop leaves for agricultural analysis."
            ],
            "Medical": [
                f"A diagnostic clinical imaging scan displaying anatomical structures.",
                f"A high-contrast medical scan for clinical diagnostics.",
                f"An imaging scan showing internal physiological details."
            ],
            "Food": [
                f"A freshly prepared gourmet dish served on a clean plate.",
                f"A delicious meal styled for food photography.",
                f"A close-up of a culinary creation ready to serve."
            ],
            "Fashion": [
                f"A stylish studio portrait showcasing contemporary fashion apparel.",
                f"An editorial shot highlighting designer clothing and styling.",
                f"A modern wardrobe collection item displayed in detail."
            ],
            "Satellite": [
                f"A high-altitude satellite map perspective showing geographic features.",
                f"An aerial view capturing complex terrain and landscape geometry.",
                f"An earth observation photograph displaying surface patterns."
            ],
            "Industrial": [
                f"A professional quality view of industrial manufacturing machinery.",
                f"An industrial equipment setup in a factory environment.",
                f"A precision engineering component within an industrial assembly."
            ],
            "General/Unknown": [
                f"A clear photograph capturing {filename_clean} in high detail.",
                f"A standard landscape or object shot showing natural details.",
                f"A multi-purpose digital image showing everyday surroundings."
            ]
        }
        
        templates = captions_map.get(domain, captions_map["General/Unknown"])
        # Seeded selection based on filename so it's consistent for the same image
        idx = sum(ord(c) for c in filename) % len(templates)
        return templates[idx]

    def get_text_embedding(self, text: str):
        # Deterministic 384-d vector based on the hash of the text
        state = random.getstate()
        h = sum(ord(c) * (i + 1) for i, c in enumerate(text))
        random.seed(h)
        emb = np.array([random.gauss(0, 1) for _ in range(384)])
        emb = emb / np.linalg.norm(emb)
        random.setstate(state)
        return emb.tolist()

    def get_image_similarity(self, img_a: Image.Image, img_b: Image.Image):
        # Resize to 16x16 to get pixel similarity
        a = np.array(img_a.convert("L").resize((16, 16))).flatten()
        b = np.array(img_b.convert("L").resize((16, 16))).flatten()
        
        # Check standard deviations for uniform solid colors
        std_a = np.std(a)
        std_b = np.std(b)
        
        if std_a == 0 and std_b == 0:
            # Both are solid colors. If they have the exact same color intensity, similarity is 1.0, otherwise 0.0.
            sim = 1.0 if a[0] == b[0] else -1.0
        elif std_a == 0 or std_b == 0:
            # One is solid color, the other is patterned. They are not very similar.
            sim = -0.5
        else:
            # Compute cosine similarity of pixel intensity vectors
            a_norm = a - np.mean(a)
            b_norm = b - np.mean(b)
            sim = np.dot(a_norm, b_norm) / (np.linalg.norm(a_norm) * np.linalg.norm(b_norm))
            
        # Map from [-1, 1] to [0.2, 0.98] to make it look realistic
        sim_scaled = 0.5 + (sim * 0.45)
        return round(float(np.clip(sim_scaled, 0.1, 1.0)), 3)


class RealModelManager:
    """Manages the real PyTorch AI models (CLIP, BLIP, Sentence Transformers)."""
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model = None
        self.clip_processor = None
        self.blip_model = None
        self.blip_processor = None
        self.st_model = None
        
        # Domain texts for zero-shot classification
        self.domain_mapping = {
            "an agricultural or farming image, crops, soil, plants, tractor": "Agriculture",
            "a medical scan, x-ray, MRI, ultrasound, biology, anatomy, surgery": "Medical",
            "a plate of food, dining, cooking, meal, recipe, grocery item": "Food",
            "a fashion model wearing clothes, apparel, dress, shirt, shoes, accessories": "Fashion",
            "a satellite view, geographic earth map, aerial landscape from plane": "Satellite",
            "an industrial scene, factory machinery, warehouse, manufacturing equipment": "Industrial",
            "a general photograph, everyday scene, landscape, household object": "General/Unknown"
        }
        self.domain_prompts = list(self.domain_mapping.keys())

    def load_clip(self, progress_callback=None):
        if self.clip_model is None:
            if progress_callback: progress_callback("Loading CLIP model (~350MB)...")
            from transformers import CLIPModel, CLIPProcessor
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def load_blip(self, progress_callback=None):
        if self.blip_model is None:
            if progress_callback: progress_callback("Loading BLIP captioning model (~990MB)...")
            from transformers import BlipForConditionalGeneration, BlipProcessor
            # Use float16 on GPU to save memory and increase speed
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.blip_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base", 
                torch_dtype=torch_dtype
            ).to(self.device)
            self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

    def load_sentence_transformer(self, progress_callback=None):
        if self.st_model is None:
            if progress_callback: progress_callback("Loading Sentence Transformer (~120MB)...")
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)

    def load_all(self, progress_callback=None):
        self.load_clip(progress_callback)
        self.load_blip(progress_callback)
        self.load_sentence_transformer(progress_callback)
        if progress_callback: progress_callback("All AI models loaded successfully!")

    def predict_domain(self, image: Image.Image, filename: str):
        self.load_clip()
        inputs = self.clip_processor(
            text=self.domain_prompts, 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            # Dot product of image and text features
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
            
        best_idx = np.argmax(probs)
        best_prompt = self.domain_prompts[best_idx]
        best_domain = self.domain_mapping[best_prompt]
        confidence = float(probs[best_idx])
        return best_domain, round(confidence, 2)

    def generate_caption(self, image: Image.Image, filename: str, domain: str):
        self.load_blip()
        inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
        
        # Modify input tensors for BLIP (which uses blip_processor, but CLIP processor yields compatible pixel values;
        # let's be clean and use blip_processor for the caption generation inputs).
        blip_inputs = self.blip_processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            # Conditionally generate captions
            out = self.blip_model.generate(**blip_inputs, max_new_tokens=50)
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
            
        # Capitalize caption nicely
        if caption:
            caption = caption.strip().capitalize()
        else:
            caption = "A photograph in the " + domain.lower() + " domain."
        return caption

    def get_text_embedding(self, text: str):
        self.load_sentence_transformer()
        # Returns a numpy array, convert to list
        emb = self.st_model.encode(text)
        return emb.tolist()

    def get_image_similarity(self, img_a: Image.Image, img_b: Image.Image):
        self.load_clip()
        inputs = self.clip_processor(images=[img_a, img_b], return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
            # L2 normalize
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            # Dot product is cosine similarity
            similarity = (image_features[0] @ image_features[1]).item()
        return round(float(similarity), 3)


# Singleton Instances
_mock_manager = None
_real_manager = None

def get_model_manager(demo_mode=False):
    global _mock_manager, _real_manager
    if demo_mode:
        if _mock_manager is None:
            _mock_manager = MockModelManager()
        return _mock_manager
    else:
        if _real_manager is None:
            _real_manager = RealModelManager()
        return _real_manager

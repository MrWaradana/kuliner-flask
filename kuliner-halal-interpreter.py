from flask import Flask, request, jsonify
from transformers import pipeline
import re
import json
import os
import requests
import joblib
import pickle
import torch
from transformers import BertForSequenceClassification, BertTokenizer

app = Flask(__name__)

ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

OLLAMA_MODEL = 'gpt-oss:120b-cloud'

# Entities defined in RASA domain.yml
ALLOWED_ENTITIES = {
    "cuisine",
    "dietary_preference",
    "location",
    "restaurant",
    "price_range",
    "menu_item",
    "day",
}

def call_ollama_entities(text: str):
    """Call local Ollama to extract entities aligned to RASA domain.
    Returns list of dicts with keys: entity, word, score, start, end.
    """
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{base_url.rstrip('/')}/api/generate"
    system = (
        "You extract entities from user text for a restaurant chatbot. "
        "Only return a JSON object with 'entities': an array of {entity, word, start, end, score}. "
        "Entity must be one of: cuisine, dietary_preference, location, restaurant, price_range, menu_item, day. "
        "- start/end are character offsets in the original text (0-based, half-open). "
        "- score is a number between 0 and 1. "
        "Do not include any explanation or extra text."
    )
    prompt = (
        f"Text: {text}\n"
        "Return strictly JSON like: {\"entities\":[{\"entity\":\"cuisine\",\"word\":\"padang\",\"start\":10,\"end\":16,\"score\":0.85}]}"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": f"<SYSTEM>{system}</SYSTEM>\n{prompt}",
        "stream": False,
        "options": {"temperature": 0.1}
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("response", "")
        # Extract JSON payload safely
        # Attempt direct parse first
        try:
            parsed = json.loads(content)
        except Exception:
            # Fallback: find first and last braces
            start_i = content.find("{")
            end_i = content.rfind("}")
            if start_i != -1 and end_i != -1 and end_i > start_i:
                parsed = json.loads(content[start_i:end_i+1])
            else:
                return []
        entities = parsed.get("entities", [])
        normalized = []
        for e in entities:
            ent_type = e.get("entity")
            if ent_type not in ALLOWED_ENTITIES:
                continue
            word = e.get("word", "")
            try:
                start = int(e.get("start", -1))
                end = int(e.get("end", -1))
                score = float(e.get("score", 0.7))
            except Exception:
                start, end, score = -1, -1, 0.7
            if start >= 0 and end >= start and word:
                normalized.append({
                    "entity": ent_type,
                    "word": word,
                    "start": start,
                    "end": end,
                    "score": score,
                })
        return normalized
    except Exception:
        return []

def is_valid_restaurant_name(word, text):
    """
    Validate if a word is likely a restaurant name.
    Filters out common verbs, question words, and unlikely restaurant names.
    """
    word_lower = word.lower().strip()
    
    # Blacklist: common words that are NOT restaurant names
    blacklist = {
        # Indonesian verbs/words
        'rekomendasi', 'rekomendasikan', 'rekomendasika', 'rekomen', 'cari', 'carikan', 
        'tolong', 'bantu', 'bantuin', 'kasih', 'kasihan', 'tunjukkan', 'tunjukin',
        'tampilkan', 'lihat', 'lihatin', 'mau', 'ingin', 'pengen', 'butuh',
        'ada', 'apa', 'mana', 'dimana', 'kemana', 'bagaimana', 'gimana',
        'bisa', 'boleh', 'jangan', 'jadi', 'jadikan',
        # English verbs/words
        'recommend', 'find', 'search', 'show', 'give', 'help', 'tell',
        'want', 'need', 'looking', 'where', 'what', 'how', 'which',
        'can', 'could', 'would', 'should', 'please',
    }
    
    if word_lower in blacklist:
        return False
    
    # Must be at least 3 characters for a valid restaurant name
    if len(word_lower) < 3:
        return False
    
    # Restaurant name indicators (positive signals)
    restaurant_indicators = [
        'warung', 'rumah makan', 'restoran', 'restaurant', 'resto', 'cafe', 'kafe',
        'kedai', 'depot', 'bakery', 'bakso', 'soto', 'nasi', 'ayam', 'sate',
        'mie', 'bakmi', 'seafood', 'grill', 'kitchen', 'house', 'corner',
        'street', 'plaza', 'mal', 'mall', 'food', 'court'
    ]
    
    # If word contains restaurant indicators, it's likely valid
    for indicator in restaurant_indicators:
        if indicator in word_lower:
            return True
    
    # If word is capitalized or title case in original text, more likely to be a proper name
    if word[0].isupper() and len(word) > 4:
        return True
    
    # If all lowercase and no indicators, probably not a restaurant
    if word.islower() and len(word) < 10:
        return False
    
    return True

def hybrid_entity_recognition(text):
    """
    Hybrid NER for RASA chatbot integration
    Detects: cuisine, dietary_preference, location, restaurant, price_range, menu_item, day
    """
    
    # 1. BERT-based NER for locations and general entities
    bert_entities = ner_pipeline(text)

    # Map BERT entities to RASA entities
    standardized_bert_entities = []
    for ent in bert_entities:
        entity_type = ent["entity_group"]
        # Map BERT's LOC to RASA's location
        if entity_type == "LOC":
            entity_type = "location"
        # Map BERT's ORG to potential restaurant names (with validation)
        elif entity_type == "ORG":
            # Validate if this is actually a restaurant name
            if is_valid_restaurant_name(ent["word"], text):
                entity_type = "restaurant"
            else:
                # Skip this entity if it's not a valid restaurant name
                continue
        
        standardized_bert_entities.append({
            "entity": entity_type,
            "word": ent["word"],
            "score": ent["score"],
            "start": ent["start"],
            "end": ent["end"],
        })

    # 2. Pattern-based NER for domain-specific entities
    regex_patterns = {
        "cuisine": r"\b(halal|chinese|italian|japanese|korean|thai|indian|mediterranean|mexican|american|french|vietnamese|middle eastern|indonesian|padang|sundanese|javanese|betawi|minang|sunda|jawa)\b",
        "dietary_preference": r"\b(halal|vegetarian|vegan|gluten[-\s]?free|dairy[-\s]?free|kosher|organic|non[-\s]?msg|no[-\s]?pork|no[-\s]?alcohol|pescatarian)\b",
        "price_range": r"\b(cheap|affordable|budget|moderate|expensive|luxury|high[-\s]?end|\$+|under\s+\d+k?|below\s+\d+k?|around\s+\d+k?)\b",
        "day": r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|weekday|weekend|senin|selasa|rabu|kamis|jumat|sabtu|minggu|hari ini|besok)\b",
        "menu_item": r"\b(nasi goreng|sate|rendang|gado[-\s]?gado|soto|bakso|mie ayam|ayam goreng|ikan bakar|nasi uduk|martabak|pempek|rawon|gudeg|pecel|chicken|beef|lamb|seafood|fish|shrimp|rice|noodles|soup|salad|burger|pizza|pasta|steak)\b"
    }

    regex_entities = []
    for label, pattern in regex_patterns.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            regex_entities.append({
                "entity": label,
                "word": match.group(),
                "score": 0.95,  # High confidence for pattern matches
                "start": match.start(),
                "end": match.end(),
            })

    # 2.5. Ollama-based NER aligned to RASA domain
    ollama_entities = call_ollama_entities(text)

    # 3. Merge BERT + Pattern-based + Ollama entities (remove duplicates based on position overlap)
    all_entities = standardized_bert_entities + regex_entities + ollama_entities
    
    # Remove overlapping entities (keep higher score)
    filtered_entities = []
    all_entities.sort(key=lambda x: x["start"])
    
    for entity in all_entities:
        is_overlap = False
        for existing in filtered_entities:
            # Check if entities overlap
            if not (entity["end"] <= existing["start"] or entity["start"] >= existing["end"]):
                is_overlap = True
                # Keep the one with higher score
                if entity["score"] > existing["score"]:
                    filtered_entities.remove(existing)
                    filtered_entities.append(entity)
                break
        
        if not is_overlap:
            filtered_entities.append(entity)
    
    # Sort by start position for consistent output
    filtered_entities.sort(key=lambda x: x["start"])

    # Final filter to allowed entities and shape normalization (RASA-friendly)
    result = []
    for e in filtered_entities:
        if e.get("entity") in ALLOWED_ENTITIES:
            result.append({
                "entity": e["entity"],
                "value": e["word"],  # RASA commonly uses 'value' for entity text
                "start": e["start"],
                "end": e["end"],
                "confidence": float(e.get("score", 0.7)),
            })

    return result

# =======================================================
# Intent Recognition Section
#========================================================

import torch.nn.functional as F

def load_intent_model(model_path="kuliner_model"):
    """Load model, tokenizer, dan label encoder."""
    model = BertForSequenceClassification.from_pretrained(model_path)
    tokenizer = BertTokenizer.from_pretrained(model_path)
    with open(f"{model_path}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    model.eval()
    return model, tokenizer, label_encoder

def get_intent(text, model_bundle, entity_list, modtext):
    """Prediksi intent dari input text menggunakan BERT classifier."""
    if text == '/session_start':
        return {
            "intent": {"name": "session_start", "confidence": 1.0},
            "entities": entity_list,
            "text": text,
            "modtext": modtext
        }

    try:
        bert_model, tokenizer, label_encoder = model_bundle
        input_text = modtext if isinstance(modtext, str) and modtext.strip() else text

        enc = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        with torch.no_grad():
            outputs = bert_model(**enc)
            logits = outputs.logits  # shape: [1, num_labels]
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            pred_id = int(torch.argmax(probs).item())
            confidence = float(probs[pred_id].item())

        intent_name = label_encoder.inverse_transform([pred_id])[0]

    except Exception:
        intent_name = "nlu_fallback"
        confidence = 0.0

    return {
        "intent": {
            "name": intent_name,
            "confidence": float(confidence)
        },
        "entities": entity_list,
        "text": text,
        "modtext": modtext
    }

# Load model sekali saat startup
model = load_intent_model("my_intent_model")

def replace_entity(text, entity_value, placeholder):
    """Replace entity value dengan placeholder dalam text."""
    pattern = re.escape(entity_value)
    return re.sub(pattern, placeholder, text, flags=re.IGNORECASE)


def get_intent_and_entity(text):
    """Extract entities dan prediksi intent dari text."""
    entities = hybrid_entity_recognition(text)
    entity_list = []
    modtext = text
    
    for ent in entities:
        entity_type = ent['entity']
        
        my_entity = {
            'value': ent['value'],
            'entity': entity_type,
            'start': ent['start'],
            'end': ent['end'],
            'confidence': ent['confidence']
        }
        entity_list.append(my_entity)
        
        # Replace entity values dengan placeholder untuk normalisasi
        placeholder_map = {
            'location': '<location>',
            'restaurant': '<restaurant>',
            'cuisine': '<cuisine>',
            'menu_item': '<menu_item>',
            'price_range': '<price_range>',
            'day': '<day>',
            'dietary_preference': '<dietary_preference>'
        }
        
        if entity_type in placeholder_map:
            modtext = replace_entity(modtext, ent['value'], placeholder_map[entity_type])
    
    hasil = get_intent(text, model, entity_list, modtext)
    
    return hasil

# ===========================
# MySQL Restaurants Endpoint
# ===========================
def _get_mysql_connection():
    # Uses environment variables:
    # MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DB
    # Defaults to localhost/root/""/kuliner_db
    import mysql.connector

    return mysql.connector.connect(
        host=os.environ.get("MYSQL_HOST", "localhost"),
        user=os.environ.get("MYSQL_USER", "root"),
        password=os.environ.get("MYSQL_PASSWORD", ""),
        database=os.environ.get("MYSQL_DB", "kuliner_db"),
    )

@app.get("/restaurants")
def get_restaurants():
    try:
        table = os.environ.get("MYSQL_TABLE", "restaurants")
        id_param = request.args.get("id")
        q = request.args.get("q", "").strip()
        limit = request.args.get("limit", "100")
        offset = request.args.get("offset", "0")

        try:
            limit_i = max(1, min(int(limit), 500))
        except Exception:
            limit_i = 100
        try:
            offset_i = max(0, int(offset))
        except Exception:
            offset_i = 0

        conn = _get_mysql_connection()
        conn.timeout = 60  # Set timeout to 1 minute
        try:
            cur = conn.cursor(dictionary=True)

            if id_param is not None:
                # Fetch single restaurant by id
                try:
                    id_i = int(id_param)
                except Exception:
                    return jsonify({"error": "invalid id"}), 400
                sql = f"SELECT * FROM {table} WHERE id = %s LIMIT 1"
                cur.execute(sql, (id_i,))
                row = cur.fetchone()
                if row is None:
                    return jsonify({"data": None, "found": False}), 404
                return jsonify({"data": row, "found": True})
            else:
                # Fetch list with optional name search
                if q:
                    sql = f"SELECT * FROM {table} WHERE name LIKE %s LIMIT %s OFFSET %s"
                    cur.execute(sql, (f"%{q}%", limit_i, offset_i))
                else:
                    sql = f"SELECT * FROM {table} LIMIT %s OFFSET %s"
                    cur.execute(sql, (limit_i, offset_i))
                rows = cur.fetchall()
                return jsonify({
                    "data": rows,
                    "count": len(rows),
                    "limit": limit_i,
                    "offset": offset_i,
                    "query": q,
                })
        finally:
            try:
                conn.close()
            except Exception:
                pass
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/entities")
def entities_endpoint():
    try:
        payload = request.get_json(force=True, silent=True) or {}
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "text is required"}), 400
        entities = hybrid_entity_recognition(text)
        return jsonify({"entities": entities})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/model/parse", methods=["POST"])
def parse():
    """
    RASA NLU HTTP API endpoint for custom NLU integration.
    
    Accepts POST requests with JSON body containing 'text' field.
    Returns RASA-compatible response with intent and entities.
    
    Request format:
    {
        "text": "user message",
        "message_id": "optional_id",
        "model": "optional_model_name"
    }
    
    Response format:
    {
        "text": "original text",
        "intent": {
            "name": "intent_name",
            "confidence": 0.95
        },
        "entities": [
            {
                "entity": "entity_type",
                "value": "entity_value",
                "start": 0,
                "end": 5,
                "confidence": 0.9,
                "extractor": "hybrid_ner"
            }
        ],
        "intent_ranking": [
            {"name": "intent_name", "confidence": 0.95}
        ]
    }
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        user_input = data.get("text", "")
        
        # Validate input
        if not isinstance(user_input, str) or not user_input.strip():
            return jsonify({
                "error": "Invalid input: 'text' field is required and must be non-empty string"
            }), 400
        
        # Log incoming request
        message_id = data.get("message_id", "")
        print(f"[RASA NLU] Message ID: {message_id}, Text: {user_input}")
        
        # Process with hybrid NER and intent classification
        response = get_intent_and_entity(user_input)
        
        # Enhance response with RASA-specific fields
        enhanced_response = {
            "text": response.get("text", user_input),
            "intent": response.get("intent", {"name": "nlu_fallback", "confidence": 0.0}),
            "entities": response.get("entities", []),
            "intent_ranking": [
                response.get("intent", {"name": "nlu_fallback", "confidence": 0.0})
            ],
            "response_selector": {}  # Optional: for retrieval intents
        }
        
        # Add extractor metadata to entities
        for entity in enhanced_response["entities"]:
            entity["extractor"] = "hybrid_ner"
        
        # Log response
        print(f"[RASA NLU] Response: Intent={enhanced_response['intent']['name']}, "
              f"Confidence={enhanced_response['intent']['confidence']:.2f}, "
              f"Entities={enhanced_response['entities']}")
        
        return jsonify(enhanced_response)
        
    except Exception as e:
        print(f"[RASA NLU] Error processing request: {str(e)}")
        return jsonify({
            "error": "Internal server error",
            "message": str(e),
            "text": data.get("text", ""),
            "intent": {"name": "nlu_fallback", "confidence": 0.0},
            "entities": []
        }), 500


if __name__ == "__main__":
    # For local testing only
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5001")), debug=True)
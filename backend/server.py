from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone
import re
import numpy as np

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app
app = FastAPI(title="Arabic AI Legal Chatbot", version="2.0.0")

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════

class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str
    role: str  # 'user' or 'assistant'
    content: str
    content_type: str = "text"  # 'text', 'file', 'analysis'
    metadata: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class MessageCreate(BaseModel):
    conversation_id: str
    content: str
    content_type: str = "text"
    metadata: Optional[Dict[str, Any]] = None

class Conversation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "New Chat"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class QuickReply(BaseModel):
    id: str
    text_ar: str
    text_en: str
    action: str

# ══════════════════════════════════════════════════════════════════════════════
# LOCAL AI ENGINE (Sentence Transformers)
# ══════════════════════════════════════════════════════════════════════════════

class LocalAIEngine:
    def __init__(self):
        self.model = None
        self.is_loaded = False
        
    def load_model(self):
        if self.is_loaded:
            return
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model...")
            self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
            self.is_loaded = True
            logger.info("✅ AI Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.is_loaded = False
    
    def split_sentences(self, text: str) -> List[str]:
        text = re.sub(r'\s+', ' ', text).strip()
        sentences = re.split(r'(?<=[.!؟。])\s+|(?<=:)\s*\n', text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]
    
    def extract_legal_sections(self, text: str) -> Dict[str, str]:
        sections = {"facts": "", "reasoning": "", "verdict": ""}
        
        facts_match = re.search(
            r'(?:الوقائع|وقائع الدعوى|تتحصل وقائع)[:\s]*(.*?)(?=الأسباب|أسباب الحكم|وحيث إن المحكمة|منطوق الحكم|حكمت المحكمة|فلهذه الأسباب|$)',
            text, re.DOTALL
        )
        reasoning_match = re.search(
            r'(?:الأسباب|أسباب الحكم|وحيث إن المحكمة)[:\s]*(.*?)(?=منطوق الحكم|حكمت المحكمة|فلهذه الأسباب|$)',
            text, re.DOTALL
        )
        verdict_match = re.search(
            r'(?:منطوق الحكم|حكمت المحكمة|فلهذه الأسباب)[:\s]*(.*)',
            text, re.DOTALL
        )
        
        if facts_match:
            sections["facts"] = facts_match.group(1).strip()
        if reasoning_match:
            sections["reasoning"] = reasoning_match.group(1).strip()
        if verdict_match:
            sections["verdict"] = verdict_match.group(1).strip()
        
        if not any(sections.values()):
            sections["facts"] = text.strip()
        
        return sections
    
    def extractive_summary(self, text: str, top_k: int = 3) -> str:
        if not self.is_loaded or not self.model:
            return text[:500] + "..."
        
        sentences = self.split_sentences(text)
        if not sentences:
            return text
        if len(sentences) <= top_k:
            return "\n".join(sentences)
        
        all_texts = sentences + [text]
        embeddings = self.model.encode(all_texts, convert_to_numpy=True)
        
        sentence_embeddings = embeddings[:-1]
        document_embedding = embeddings[-1]
        
        norms_s = np.linalg.norm(sentence_embeddings, axis=1, keepdims=True)
        norm_d = np.linalg.norm(document_embedding)
        norms_s = np.where(norms_s == 0, 1, norms_s)
        norm_d = max(norm_d, 1e-8)
        
        similarities = np.dot(sentence_embeddings / norms_s, document_embedding / norm_d)
        ranked_indices = np.argsort(similarities)[::-1][:top_k]
        ranked_indices = sorted(ranked_indices)
        
        return "\n".join([sentences[i] for i in ranked_indices])
    
    def classify_case(self, text: str) -> Dict[str, Any]:
        """Simple keyword-based classification for Arabic legal cases"""
        classifications = {
            "labor": {
                "name_ar": "قضية عمالية",
                "name_en": "Labor Case",
                "keywords": ["عمل", "راتب", "فصل", "تعويض", "عقد عمل", "استقالة", "مكافأة", "إجازة"]
            },
            "commercial": {
                "name_ar": "قضية تجارية",
                "name_en": "Commercial Case",
                "keywords": ["تجاري", "شركة", "عقد", "تعاقد", "دين", "كمبيالة", "شيك", "مبيع"]
            },
            "civil": {
                "name_ar": "قضية مدنية",
                "name_en": "Civil Case",
                "keywords": ["مدني", "ملكية", "إيجار", "تعويض", "ضرر", "مسؤولية"]
            },
            "family": {
                "name_ar": "قضية أحوال شخصية",
                "name_en": "Family Case",
                "keywords": ["طلاق", "نفقة", "حضانة", "زواج", "ميراث", "وصية"]
            }
        }
        
        text_lower = text.lower()
        best_match = None
        best_score = 0
        matched_keywords = []
        
        for case_type, info in classifications.items():
            score = 0
            current_matches = []
            for keyword in info["keywords"]:
                if keyword in text_lower:
                    score += 1
                    current_matches.append(keyword)
            if score > best_score:
                best_score = score
                best_match = case_type
                matched_keywords = current_matches
        
        if best_match:
            return {
                "case_type": best_match,
                "name_ar": classifications[best_match]["name_ar"],
                "name_en": classifications[best_match]["name_en"],
                "confidence": min(0.95, 0.5 + (best_score * 0.1)),
                "matched_keywords": matched_keywords
            }
        
        return {
            "case_type": "general",
            "name_ar": "قضية عامة",
            "name_en": "General Case",
            "confidence": 0.5,
            "matched_keywords": []
        }
    
    def analyze_case(self, text: str) -> Dict[str, Any]:
        """Full case analysis"""
        sections = self.extract_legal_sections(text)
        classification = self.classify_case(text)
        
        # Generate summaries
        facts_summary = self.extractive_summary(sections["facts"], top_k=2) if sections["facts"] else None
        reasoning_summary = self.extractive_summary(sections["reasoning"], top_k=2) if sections["reasoning"] else None
        verdict_summary = sections["verdict"] if sections["verdict"] else None
        
        # Extract entities
        entities = self.extract_entities(text)
        
        return {
            "classification": classification,
            "summary": {
                "facts": facts_summary,
                "reasoning": reasoning_summary,
                "verdict": verdict_summary
            },
            "entities": entities,
            "recommendation": self.generate_recommendation(classification, entities)
        }
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract key entities from legal text"""
        entities = {}
        
        # Extract amounts
        amount_patterns = [
            r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:ريال|ر\.س|SAR)',
            r'مبلغ[\s:]*([\d,]+)',
            r'قدره[\s:]*([\d,]+)'
        ]
        for pattern in amount_patterns:
            match = re.search(pattern, text)
            if match:
                entities["compensation_amount"] = match.group(1)
                break
        
        # Extract dates
        date_pattern = r'(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})'
        date_match = re.search(date_pattern, text)
        if date_match:
            entities["date"] = f"{date_match.group(1)}/{date_match.group(2)}/{date_match.group(3)}"
        
        # Extract parties
        plaintiff_pattern = r'المدعي[:\s]*([^،.]+)'
        defendant_pattern = r'المدعى عليه[:\s]*([^،.]+)'
        
        plaintiff_match = re.search(plaintiff_pattern, text)
        defendant_match = re.search(defendant_pattern, text)
        
        if plaintiff_match:
            entities["plaintiff"] = plaintiff_match.group(1).strip()[:50]
        if defendant_match:
            entities["defendant"] = defendant_match.group(1).strip()[:50]
        
        return entities
    
    def generate_recommendation(self, classification: Dict, entities: Dict) -> Dict[str, Any]:
        """Generate recommendation based on analysis"""
        case_type = classification.get("name_ar", "قضية عامة")
        
        recommendations = {
            "قضية عمالية": {
                "ar": "بناءً على تحليل القضية، يُنصح بالتركيز على إثبات العلاقة التعاقدية وتوثيق المستحقات المالية. تأكد من تقديم عقد العمل وكشوف الرواتب كأدلة داعمة.",
                "en": "Based on the case analysis, it is recommended to focus on proving the contractual relationship and documenting financial entitlements."
            },
            "قضية تجارية": {
                "ar": "يُنصح بمراجعة العقود التجارية والتأكد من وجود جميع المستندات الداعمة للمطالبة المالية.",
                "en": "It is recommended to review commercial contracts and ensure all supporting documents for the financial claim are available."
            },
            "قضية مدنية": {
                "ar": "يُنصح بتوثيق الأضرار المادية والمعنوية بشكل دقيق مع تقديم الأدلة الداعمة.",
                "en": "It is recommended to document material and moral damages accurately with supporting evidence."
            }
        }
        
        rec = recommendations.get(case_type, {
            "ar": "يُنصح بمراجعة جميع المستندات القانونية والتشاور مع محامٍ متخصص.",
            "en": "It is recommended to review all legal documents and consult with a specialized lawyer."
        })
        
        return {
            "recommendation_ar": rec["ar"],
            "recommendation_en": rec["en"],
            "direction": "neutral",
            "confidence": classification.get("confidence", 0.5)
        }
    
    def generate_response(self, user_message: str, context: Optional[str] = None) -> str:
        """Generate AI response based on user message"""
        message_lower = user_message.lower()
        
        # Check for greetings
        greetings = ["مرحبا", "السلام عليكم", "أهلا", "hello", "hi"]
        if any(g in message_lower for g in greetings):
            return """مرحباً بك في المساعد الذكي للقضايا القانونية! 🏛️

أنا هنا لمساعدتك في:
• تحليل النصوص القانونية
• تلخيص القضايا
• تصنيف أنواع القضايا
• استخراج المعلومات الهامة

يمكنك إرسال نص قضية أو رفع ملف للتحليل.

Welcome to the AI Legal Assistant! I can help you analyze legal texts, summarize cases, and extract key information."""
        
        # Check for help request
        help_keywords = ["مساعدة", "help", "كيف", "ماذا تفعل"]
        if any(k in message_lower for k in help_keywords):
            return """يمكنني مساعدتك في:

📋 **تحليل القضايا**: أرسل نص القضية وسأقوم بتحليلها شاملاً
📝 **تلخيص النصوص**: يمكنني تلخيص النصوص القانونية الطويلة
🏷️ **تصنيف القضايا**: تحديد نوع القضية (عمالية، تجارية، مدنية، إلخ)
📎 **رفع الملفات**: يمكنك رفع ملفات PDF أو DOCX للتحليل

**كيفية الاستخدام:**
ببساطة أرسل نص القضية أو استخدم زر 📎 لرفع ملف"""
        
        # Check if it looks like a legal case
        legal_keywords = ["محكمة", "قضية", "مدعي", "مدعى عليه", "حكم", "دعوى", "تعويض", "عقد"]
        is_legal_text = any(k in message_lower for k in legal_keywords) or len(user_message) > 200
        
        if is_legal_text:
            # Perform analysis
            analysis = self.analyze_case(user_message)
            
            response = f"""📊 **نتيجة التحليل**

🏷️ **تصنيف القضية:**
{analysis['classification']['name_ar']} ({analysis['classification']['name_en']})
الثقة: {analysis['classification']['confidence']*100:.0f}%
"""
            
            if analysis['classification'].get('matched_keywords'):
                response += f"الكلمات المطابقة: {', '.join(analysis['classification']['matched_keywords'][:5])}\n"
            
            if analysis['summary']['facts']:
                response += f"\n📌 **ملخص الوقائع:**\n{analysis['summary']['facts'][:300]}...\n"
            
            if analysis['summary']['verdict']:
                response += f"\n⚖️ **منطوق الحكم:**\n{analysis['summary']['verdict'][:200]}...\n"
            
            if analysis['entities']:
                response += "\n📋 **البيانات المستخرجة:**\n"
                if analysis['entities'].get('compensation_amount'):
                    response += f"• المبلغ: {analysis['entities']['compensation_amount']} ريال\n"
                if analysis['entities'].get('date'):
                    response += f"• التاريخ: {analysis['entities']['date']}\n"
                if analysis['entities'].get('plaintiff'):
                    response += f"• المدعي: {analysis['entities']['plaintiff']}\n"
                if analysis['entities'].get('defendant'):
                    response += f"• المدعى عليه: {analysis['entities']['defendant']}\n"
            
            response += f"\n💡 **التوصية:**\n{analysis['recommendation']['recommendation_ar']}"
            
            return response
        
        # Default response
        return """شكراً لرسالتك! 📩

للحصول على تحليل قانوني، يرجى:
1. إرسال نص القضية أو الحكم القانوني
2. أو رفع ملف PDF/DOCX

يمكنك أيضاً استخدام الأزرار السريعة أدناه للبدء.

To get legal analysis, please send a case text or upload a PDF/DOCX file."""

# Initialize AI Engine
ai_engine = LocalAIEngine()

# ══════════════════════════════════════════════════════════════════════════════
# QUICK REPLIES
# ══════════════════════════════════════════════════════════════════════════════

QUICK_REPLIES = [
    QuickReply(id="analyze", text_ar="تحليل قضية", text_en="Analyze Case", action="analyze"),
    QuickReply(id="summarize", text_ar="تلخيص نص", text_en="Summarize Text", action="summarize"),
    QuickReply(id="classify", text_ar="تصنيف القضية", text_en="Classify Case", action="classify"),
    QuickReply(id="help", text_ar="مساعدة", text_en="Help", action="help"),
]

# ══════════════════════════════════════════════════════════════════════════════
# API ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@api_router.get("/")
async def root():
    return {"message": "Arabic AI Legal Chatbot API", "version": "2.0.0"}

@api_router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "ai_loaded": ai_engine.is_loaded,
        "version": "2.0.0"
    }

# ── Conversations ─────────────────────────────────────────────────────────────

@api_router.post("/conversations", response_model=Conversation)
async def create_conversation():
    conv = Conversation()
    doc = conv.model_dump()
    doc['created_at'] = doc['created_at'].isoformat()
    doc['updated_at'] = doc['updated_at'].isoformat()
    await db.conversations.insert_one(doc)
    return conv

@api_router.get("/conversations", response_model=List[Conversation])
async def get_conversations():
    convs = await db.conversations.find({}, {"_id": 0}).sort("updated_at", -1).to_list(100)
    for conv in convs:
        if isinstance(conv.get('created_at'), str):
            conv['created_at'] = datetime.fromisoformat(conv['created_at'])
        if isinstance(conv.get('updated_at'), str):
            conv['updated_at'] = datetime.fromisoformat(conv['updated_at'])
    return convs

@api_router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    conv = await db.conversations.find_one({"id": conversation_id}, {"_id": 0})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv

@api_router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    await db.conversations.delete_one({"id": conversation_id})
    await db.messages.delete_many({"conversation_id": conversation_id})
    return {"status": "deleted"}

@api_router.patch("/conversations/{conversation_id}")
async def update_conversation_title(conversation_id: str, title: str):
    await db.conversations.update_one(
        {"id": conversation_id},
        {"$set": {"title": title, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return {"status": "updated"}

# ── Messages ──────────────────────────────────────────────────────────────────

@api_router.get("/conversations/{conversation_id}/messages", response_model=List[Message])
async def get_messages(conversation_id: str):
    messages = await db.messages.find(
        {"conversation_id": conversation_id}, 
        {"_id": 0}
    ).sort("timestamp", 1).to_list(1000)
    
    for msg in messages:
        if isinstance(msg.get('timestamp'), str):
            msg['timestamp'] = datetime.fromisoformat(msg['timestamp'])
    return messages

@api_router.post("/conversations/{conversation_id}/messages", response_model=Message)
async def create_message(conversation_id: str, message: MessageCreate):
    # Create user message
    user_msg = Message(
        conversation_id=conversation_id,
        role="user",
        content=message.content,
        content_type=message.content_type,
        metadata=message.metadata
    )
    
    # Save user message
    user_doc = user_msg.model_dump()
    user_doc['timestamp'] = user_doc['timestamp'].isoformat()
    await db.messages.insert_one(user_doc)
    
    # Update conversation timestamp and title if first message
    conv = await db.conversations.find_one({"id": conversation_id})
    if conv and conv.get("title") == "New Chat":
        # Set title from first message
        title = message.content[:50] + "..." if len(message.content) > 50 else message.content
        await db.conversations.update_one(
            {"id": conversation_id},
            {"$set": {"title": title, "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
    else:
        await db.conversations.update_one(
            {"id": conversation_id},
            {"$set": {"updated_at": datetime.now(timezone.utc).isoformat()}}
        )
    
    return user_msg

@api_router.post("/chat")
async def chat(message: MessageCreate):
    """Process message and generate AI response"""
    # Generate AI response
    ai_response = ai_engine.generate_response(message.content)
    
    # Create assistant message
    assistant_msg = Message(
        conversation_id=message.conversation_id,
        role="assistant",
        content=ai_response,
        content_type="text"
    )
    
    # Save to database
    doc = assistant_msg.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    await db.messages.insert_one(doc)
    
    return assistant_msg

# ── Quick Replies ─────────────────────────────────────────────────────────────

@api_router.get("/quick-replies")
async def get_quick_replies():
    return [qr.model_dump() for qr in QUICK_REPLIES]

# ── File Upload ───────────────────────────────────────────────────────────────

@api_router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload and extract text from PDF, DOCX, or TXT files"""
    allowed_extensions = [".pdf", ".docx", ".txt"]
    ext = os.path.splitext(file.filename)[1].lower() if file.filename else ""
    
    if ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}")
    
    content = await file.read()
    
    # Max 10MB
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum 10MB.")
    
    try:
        text = ""
        if ext == ".txt":
            text = content.decode('utf-8')
        elif ext == ".pdf":
            try:
                import PyPDF2
                import io
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
                text = "\n".join([page.extract_text() or "" for page in pdf_reader.pages])
            except Exception as e:
                logger.error(f"PDF extraction error: {e}")
                raise HTTPException(status_code=400, detail="Could not extract text from PDF")
        elif ext == ".docx":
            try:
                from docx import Document
                import io
                doc = Document(io.BytesIO(content))
                text = "\n".join([para.text for para in doc.paragraphs])
            except Exception as e:
                logger.error(f"DOCX extraction error: {e}")
                raise HTTPException(status_code=400, detail="Could not extract text from DOCX")
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the file")
        
        return {"filename": file.filename, "text": text, "length": len(text)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/analyze")
async def analyze_text(data: dict):
    """Analyze legal text"""
    text = data.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="No text provided")
    
    analysis = ai_engine.analyze_case(text)
    return analysis

# Include the router
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Arabic AI Legal Chatbot...")
    ai_engine.load_model()
    logger.info("✅ Server ready")

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()

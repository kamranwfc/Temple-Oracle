# ollama_service.py
import asyncio
from typing import Dict, List, Optional
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.schema import BaseOutputParser
from langchain.memory import ConversationSummaryBufferMemory
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import re
from fastapi import HTTPException
from constants import SYSTEM_PROMPT, CONTEXT_TEMPLATE, RAG_QUERY_TEMPLATE, MODEL_NAME

class ResponseParser(BaseOutputParser):
    """Custom parser to handle multiple replies if needed"""
    
    def parse(self, text: str) -> Dict:
        # Check if response contains numbered list (multiple replies)
        lines = text.strip().split('\n')
        replies = []
        current_reply = ""
        
        for line in lines:
            # Check for numbered format (1., 2., etc.)
            if re.match(r'^\d+\.', line.strip()):
                if current_reply:
                    replies.append(current_reply.strip())
                current_reply = re.sub(r'^\d+\.\s*', '', line.strip())
            else:
                if current_reply:
                    current_reply += " " + line.strip()
                else:
                    current_reply = line.strip()
        
        if current_reply:
            replies.append(current_reply.strip())
        
        return {
            "replies": replies if len(replies) > 1 else [text.strip()],
            "reply_count": len(replies) if len(replies) > 1 else 1
        }

class OptimizedLLMService:
    def __init__(self, model_name: str = MODEL_NAME, timeout: int = 220):
        self.model_name = model_name
        self.timeout = timeout
        self.llm = None
        self.embeddings = None
        self.vector_store = None
        self.memory_store = {}  # Store conversation memories per session
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize LangChain components"""
        try:
            # Initialize Ollama LLM
            self.llm = Ollama(
                model=self.model_name,
                temperature=0.7,
                timeout=self.timeout
            )
            
            # Initialize embeddings for RAG
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            print(" LLM Service initialized successfully")
            
        except Exception as e:
            print(f" Failed to initialize LLM service: {e}")
            raise
    
    def _build_compact_context(self, relevant_context: Dict, chat_history: List[Dict]) -> str:
        """Build optimized context string"""
        context = CONTEXT_TEMPLATE.format(
            agent_name=relevant_context.get("agent_name", "Agent"),
            agent_role=relevant_context.get("agent_role", "Customer Service Rep"),
            agent_email=relevant_context.get("email", ""),
            agent_age = relevant_context.get("age",""),
            agent_phone = relevant_context.get("phone",""),
            agent_biography = relevant_context.get("biography",""),
            agent_speciality =relevant_context.get("speciality",""),
            agent_region = relevant_context.get("region",""),
            customer_name=relevant_context.get("customer_name", "Customer"),
            customer_email=relevant_context.get("customer_email", ""),

            recent_activity="; ".join(relevant_context.get("recent_activity", [])),
            recent_calls= ";".join(relevant_context.get("recent_calls",[])),
            instructions=relevant_context.get("instructions", "Provide helpful customer service")
        )
        vector_store_context = relevant_context.get("vector_store_context", "")
        if vector_store_context:
            context += vector_store_context
        
        # Format recent chat history
        if chat_history:
            history_text = "\n".join([
                f"{'User' if 'user' in msg else 'Agent'}: {msg.get('user') or msg.get('agent')}"
                for msg in chat_history[-6:]  # Only last 6 messages
            ])
        else:
            history_text = "No previous conversation."
        
        return context, history_text
    
    async def create_session_knowledge_base(self, session_data: Dict) -> Optional[FAISS]:
        """Create RAG knowledge base from session data (one-time setup)"""
        try:
            documents = []
            
            # Extract key information as documents
            profile = session_data.get("profile_info", {})
            
            # Add recent orders as searchable documents
            recent_orders = profile.get("recent_orders", [])
            for order in recent_orders:
                documents.append(Document(
                    page_content=f"Customer order: {order}",
                    metadata={"type": "order", "customer": session_data.get("customer_info", {}).get("customer_name", "")}
                ))
            
            # Add call history as documents
            recent_calls = profile.get("recent_calls", {})
            for call_type, calls in recent_calls.items():
                for call in calls:
                    call_text = " ".join([f"{k}: {v}" for item in call for k, v in item.items()])
                    documents.append(Document(
                        page_content=f"Previous {call_type}: {call_text}",
                        metadata={"type": "call_history", "call_type": call_type}
                    ))
            
            if documents:
                # Create vector store
                vector_store = FAISS.from_documents(documents, self.embeddings)
                return vector_store
            
            return None
            
        except Exception as e:
            print(f" Could not create knowledge base: {e}")
            return None
    
    async def get_relevant_context_from_rag(self, vector_store: FAISS, query: str, k: int = 3) -> str:
        """Get relevant context using RAG"""
        try:
            if not vector_store:
                return ""
            
            docs = vector_store.similarity_search(query, k=k)
            return "\n".join([doc.page_content for doc in docs])
            
        except Exception as e:
            print(f" RAG search failed: {e}")
            return ""
    
    async def generate_response(
        self, 
        user_message: str, 
        relevant_context: Dict, 
        chat_history: List[Dict],
        vector_store: Optional[FAISS] = None
    ) -> Dict:
        """Generate optimized response using single LLM call"""
        try:
            # Build compact context
            #context, history_text = self._build_compact_context(relevant_context, chat_history)
            context = relevant_context
            history_text = chat_history
            # print(context)
            # print(history_text)
            # Use RAG to get additional relevant context
            # rag_context = ""
            # if vector_store:
            #     rag_context = await self.get_relevant_context_from_rag(vector_store, user_message)
            #     if rag_context:
            #         context += f"\n\n=== RELEVANT BACKGROUND ===\n{rag_context}"
            
            # Create prompt template
            prompt_template = PromptTemplate(
                template=SYSTEM_PROMPT,
                input_variables=["context", "chat_history"]
            )
            
            # Format the full prompt
            formatted_prompt = prompt_template.format(
                context=context,
                chat_history= history_text
            ) + f"\n\nCustomer: {user_message}\nAgent:"
            #print(formatted_prompt)
            # Single LLM call with timeout
            response = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    None, 
                    lambda: self.llm(formatted_prompt)
                ),
                timeout=self.timeout
            )
            
            # Parse response
            parser = ResponseParser()
            parsed_response = parser.parse(response)
            
            return {
                "replies": parsed_response["replies"],
                "reply_count": parsed_response["reply_count"],
                "status": "success",
                "context_used": len(context),
                "rag_enhanced": True
            }
            
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, 
                detail=f"Response generation timed out after {self.timeout} seconds"
            )
        except Exception as e:
            print(f" Response generation failed: {e}")
            raise HTTPException(
                status_code=500, 
                detail=f"Response generation failed: {str(e)}"
            )
    
    async def health_check(self) -> bool:
        """Check if the service is healthy"""
        try:
            test_response = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    None, 
                    lambda: self.llm("Hello")
                ),
                timeout=10
            )
            return bool(test_response)
        except:
            return False

# Global service instance

llm_service = OptimizedLLMService()

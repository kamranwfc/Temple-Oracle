import os
from typing import Optional, Dict, List, Any
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorGridFSBucket
from datetime import datetime, timedelta
from bson import ObjectId
import uuid
import io
import tempfile
from langchain.vectorstores import FAISS

class DatabaseManager:
    def __init__(self):
        self.client = None
        self.db = None
        self.sessions_collection = None
        self.fs_bucket = None
        self._session_cache = {}
        self.cache_ttl = timedelta(minutes=10)

    async def connect(self):
        mongo_url = os.getenv("MONGODB_URL", "mongodb+srv://kamranraufwfc:kamran2270%40@cluster0.ovzelml.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
        db_name = os.getenv("DB_NAME", "chatbot_db")

        self.client = AsyncIOMotorClient(mongo_url)
        self.db = self.client[db_name]
        self.sessions_collection = self.db.sessions
        self.fs_bucket = AsyncIOMotorGridFSBucket(self.db)

        await self.client.admin.command('ping')
        print("✅ Connected to MongoDB")

    async def disconnect(self):
        if self.client:
            self.client.close()
            print("🔌 Disconnected from MongoDB")

    def _get_cache_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def _is_cache_valid(self, cache_entry: Dict) -> bool:
        if not cache_entry:
            return False
        cache_time = cache_entry.get('cached_at')
        if not cache_time:
            return False
        return datetime.now() - cache_time < self.cache_ttl

    async def get_session(self, session_id: str) -> Optional[Dict]:
        cache_key = self._get_cache_key(session_id)
        if cache_key in self._session_cache:
            cache_entry = self._session_cache[cache_key]
            if self._is_cache_valid(cache_entry):
                return cache_entry['data']

        session = await self.sessions_collection.find_one({"_id": session_id})
        if session:
            self._session_cache[cache_key] = {
                'data': session,
                'cached_at': datetime.now()
            }

        return session

    async def update_chat_history(self, session_id: str, new_message: Dict, agent_reply: str):
        try:
            cache_key = self._get_cache_key(session_id)
            if cache_key in self._session_cache:
                cached_session = self._session_cache[cache_key]['data']
                if 'chat_history' not in cached_session:
                    cached_session['chat_history'] = []
                cached_session['chat_history'].extend([
                    {"user": new_message["message"], "timestamp": new_message.get("timestamp", datetime.now())},
                    {"agent": agent_reply, "timestamp": datetime.now()}
                ])
                self._session_cache[cache_key]['cached_at'] = datetime.now()

            await self.sessions_collection.update_one(
                {"_id": session_id},
                {
                    "$push": {
                        "chat_history": {
                            "$each": [
                                {"user": new_message["message"], "timestamp": new_message.get("timestamp", datetime.now())},
                                {"agent": agent_reply, "timestamp": datetime.now()}
                            ]
                        }
                    }
                }
            )
            return True
        except Exception as e:
            print(f" Error updating chat history: {e}")
            return False

    async def create_session(self, session_data: Dict) -> bool:
        try:
            session_data["created_at"] = datetime.now()
            session_data["updated_at"] = datetime.now()

            await self.sessions_collection.insert_one(session_data)

            cache_key = self._get_cache_key(session_data["_id"])
            self._session_cache[cache_key] = {
                'data': session_data,
                'cached_at': datetime.now()
            }
            return True
        except Exception as e:
            print(f"❌ Error creating session: {e}")
            return False

    def extract_relevant_context(self, session: Dict) -> Dict:
        profile = session.get("profile_info", {})
        personal = profile.get("personal_details", {})
        customer = session.get("customer_info", {})

        relevant_context = {
            "agent_name": personal.get("name", "Agent"),
            "agent_role": personal.get("profession", "Customer Service Representative"),
            "biography": personal.get("biography", ""),
            "speciality": personal.get("speciality", ""),
            "age": personal.get("age", ""),
            "short_description": personal.get("short_description", ""),
            "region": personal.get("region", ""),
            "phone": personal.get("phone", ""),
            "email": personal.get("email", ""),
            "customer_name": customer.get("customer_name", "Customer"),
            "customer_email": customer.get("customer_email", ""),
            "instructions": session.get("sys_instruction", {}).get("instructions", ""),
            "recent_activity": [],
            "recent_calls":{
                "customer_calls": [],
                "favorite_calls": []

            }
        }

        recent_orders = profile.get("recent_orders", [])
        if recent_orders:
            relevant_context["recent_activity"] = recent_orders[-3:]
        recent_calls = profile.get("recent_calls", {})
        customer_calls = recent_calls.get("customer_call", [])
        favorite_calls = recent_calls.get("favorite_call", [])
        relevant_context["recent_calls"]["customer_calls"] = customer_calls[-5:]
        relevant_context["recent_calls"]["favorite_calls"] = favorite_calls[-5:]

        return relevant_context
    async def update_session_fields(self, session_id: str, fields: dict):
     update_fields = {}

     if "sys_instruction" in fields:
        update_fields["sys_instruction"] = fields["sys_instruction"]
     if "profile_info" in fields:
        update_fields["profile_info"] = fields["profile_info"]
     if "customer_info" in fields:
        update_fields["customer_info"] = fields["customer_info"]
     update_fields["updated_at"] = datetime.now()

     if update_fields:
        result = await self.sessions_collection.update_one(
            {"_id": session_id},
            {"$set": update_fields}
        )
        print(f"[Mongo] Matched: {result.matched_count}, Modified: {result.modified_count}")
    def get_recent_chat_history(self, session: Dict, limit: int = 10) -> List[Dict]:
        chat_history = session.get("chat_history", [])
        return chat_history[-limit:] if chat_history else []

    async def upload_file_to_gridfs(self, file_data: bytes, filename: str, content_type: str):
        return await self.fs_bucket.upload_from_stream(filename, file_data, metadata={"content_type": content_type})

    async def delete_file_from_gridfs(self, gridfs_id):
        try:
            await self.fs_bucket.delete(gridfs_id)
        except Exception as e:
            print(f"❌ Error deleting GridFS file: {e}")

    @property
    def knowledge_base(self):
        return self.db["knowledge_base"]

    def now(self):
        return datetime.now()

    async def save_vectorstore_to_gridfs(self, faiss_bytes: bytes, pkl_bytes: bytes, filename: str):
        try:
            # Delete existing files if they exist
            async for file in self.fs_bucket.find({"filename": {"$in": [f"{filename}.faiss", f"{filename}.pkl"]}}):
                await self.fs_bucket.delete(file["_id"])

            # Upload index.faiss
            await self.fs_bucket.upload_from_stream(
                filename=f"{filename}.faiss",
                source=io.BytesIO(faiss_bytes),
                metadata={"type": "faiss", "source_file": filename}
            )

            # Upload index.pkl
            await self.fs_bucket.upload_from_stream(
                filename=f"{filename}.pkl",
                source=io.BytesIO(pkl_bytes),
                metadata={"type": "pkl", "source_file": filename}
            )
            print(f"✅ Saved vectorstore for {filename} to GridFS")
            return True

        except Exception as e:
            print(f"❌ Error saving vectorstore to GridFS: {e}")
            return False


    async def download_all_vectorstores(self, local_folder: str = "vector_store"):
        os.makedirs(local_folder, exist_ok=True)
        file_list = await self.fs_bucket.find({}).to_list(None)

        for file_doc in file_list:
            filename = file_doc["filename"]
            local_path = os.path.join(local_folder, filename)

            if not os.path.exists(local_path):
                grid_out = await self.fs_bucket.open_download_stream(file_doc["_id"])
                with open(local_path, "wb") as f:
                    while True:
                        chunk = await grid_out.read(1024 * 1024)  # 1MB chunks
                        if not chunk:
                            break
                        f.write(chunk)
                print(f"✅ Downloaded: {filename}")

# Global database manager instance
db_manager = DatabaseManager()
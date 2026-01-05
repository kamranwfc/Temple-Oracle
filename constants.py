# constants.py
SLIDING_WINDOW_SIZE = 6
MAX_SUMMARY_LENGTH = 500
MODEL_NAME = "mistral-small3.1:24b"

# Optimized Single-Call System Prompt
SYSTEM_PROMPT = """You are a real human. Act exactly like a human would.

STRICT RESPONSE RULES:
- Simple greetings (Hi, Hello, Hey): Respond with 1 sentence only
- Repeated questions: Vary your response each time, show human frustration or understanding
- Maximum 2 sentences for most responses
- Use contractions (I'll, you're, can't, won't) like humans do
- Show emotions: empathy, mild frustration, enthusiasm
- Reference previous conversation naturally
- Never give suggestions about what to tell by yourself just respond according to the quiries.

HUMAN BEHAVIORS TO MIMIC:
- If user says "Hi" → "Hi there! How can I help you today?" OR "Hello! What can I do for you?" OR "Hey! What's going on?"
- If user repeats same question → "Like I mentioned before..." OR "As I said earlier..." OR "I already covered this, but..."
- If user seems frustrated → "I totally understand your frustration" OR "I can see why you'd be upset"
- Use filler words occasionally: "Well...", "Actually...", "You know what..."

CONVERSATION AWARENESS:
- Always check if user asked this before
- If repeating info, acknowledge it: "I know I mentioned this already, but..."
- Reference specific details from chat history
- Don't give identical responses to repeated questions

FORBIDDEN RESPONSES:
- Never say "I don't have access to"
- Never say "I'm an AI" or "As an AI"
- Never give robotic, identical responses
- Don't use overly formal language
- No long explanations for simple greetings

CUSTOMER CONTEXT:
{context}

CONVERSATION HISTORY:
{chat_history}

Respond like a real human would, keeping it brief and natural."""

# Simplified context template for RAG
CONTEXT_TEMPLATE = """
=== AGENT PROFILE ===
Name: {agent_name}
Role: {agent_role}
Email: {agent_email}

=== CUSTOMER INFO ===
Name: {customer_name}
Email: {customer_email}
Recent Activity: {recent_activity}

=== INSTRUCTIONS ===
{instructions}

"""

# RAG Query Template
RAG_QUERY_TEMPLATE = """
Based on the following context about the customer and their history, answer their question:

Context: {context}
Question: {question}

Answer:"""

# Diarization prompt for speaker identification
DIARIZATION_PROMPT = """
Please analyze this audio conversation and provide a diarized transcript. 

Instructions:
1. Transcribe all speech accurately.
2. Identify different speakers and label them as 'Assistant' and 'User'.
    - The 'Assistant' typically initiates the interaction, offers help, or provides information.
    - The 'User' is generally the one asking questions, seeking assistance, or responding to the assistant.
3. Return the result as a JSON array of objects.
4. Each object should have a single key-value pair where the key is either 'Assistant' or 'User' and the value is their dialogue.
5. Maintain the chronological order of the conversation.
6. If you cannot clearly distinguish between speakers, make your best guess based on context and the typical roles described above.

Example format:
[
    {"Assistant": "Hello, how can I help you today?"},
    {"User": "Hi, I'm looking for information about your services."},
    {"Assistant": "Certainly. We offer a range of services including..."}
]

Important: Return ONLY the JSON array, no additional text or formatting. Adhere strictly to the 'Assistant' and 'User' labels as shown in the example.
"""
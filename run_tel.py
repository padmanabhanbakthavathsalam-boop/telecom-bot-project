import os
import lancedb

from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters, ContextTypes

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import LanceDB
from langchain_community.llms import Ollama

# -----------------------------
# DISABLE LANGCHAIN TRACING
# -----------------------------
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# -----------------------------
# CONFIG
# -----------------------------
TOKEN = "8699273875:AAHYJTB6p2W_JyQMK5Ex0bSHw_DhcbO0nm4"
LANCEDB_PATH = "./lancedb"

# -----------------------------
# MEMORY (LAST 3 CONVERSATIONS PER USER)
# -----------------------------
user_memory = {}

def get_memory(chat_id):
    return user_memory.get(chat_id, [])

def update_memory(chat_id, query, answer):
    if chat_id not in user_memory:
        user_memory[chat_id] = []

    user_memory[chat_id].append((query, answer))
    user_memory[chat_id] = user_memory[chat_id][-3:]  # keep last 3

# -----------------------------
# LOAD EMBEDDINGS + VECTOR DB
# -----------------------------
print("🔄 Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("🔄 Connecting to LanceDB...")
db = lancedb.connect(LANCEDB_PATH)

vectorstore = LanceDB(
    connection=db,
    table_name="rag_table",
    embedding=embeddings
)

print("✅ Vector DB ready\n")

# -----------------------------
# LOAD LLM
# -----------------------------
print("🔄 Loading Ollama model (phi)...")
llm = Ollama(model="phi")
print("✅ LLM ready\n")

# -----------------------------
# NORMAL MESSAGE HANDLER
# -----------------------------
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Use /ask <your question> or /help or /image")

# -----------------------------
# HELP COMMAND
# -----------------------------
async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Usage: Ask question to Vector database related to Company profile, Receipe, Tech FAQS"
    )

# -----------------------------
# IMAGE COMMAND (NEW)
# -----------------------------
async def image_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("option not available currently")

# -----------------------------
# /ASK HANDLER
# -----------------------------
async def ask_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):

    chat_id = update.message.chat_id
    query = " ".join(context.args)

    if not query:
        await update.message.reply_text("❗ Usage: /ask <your question>")
        return

    print("\n🔍 Query:", query)

    try:
        # STEP 1: RETRIEVE
        results = vectorstore.similarity_search_with_score(query, k=1)

        if not results:
            await update.message.reply_text("⚠️ No relevant data found.")
            return

        doc, score = results[0]
        context_text = doc.page_content
        category = doc.metadata.get("category")

        print("✅ Retrieved chunk (score:", round(score, 4), ")")

        # STEP 2: MEMORY
        history = get_memory(chat_id)
        history_text = ""
        for q, a in history:
            history_text += f"User: {q}\nBot: {a}\n"

        # STEP 3: PROMPT
        prompt = f"""
Previous conversation:
{history_text}

Context:
{context_text}

Question:
{query}

Answer:
"""

        # STEP 4: LLM
        response = llm.invoke(prompt)

        print("🤖 Answer generated\n")

        # STEP 5: UPDATE MEMORY
        update_memory(chat_id, query, response)

        # STEP 6: REPLY
        reply = f"""
📂 Category: {category}

📖 Answer:
{response}
"""

        await update.message.reply_text(reply)

    except Exception as e:
        print("❌ Error:", str(e))
        await update.message.reply_text("⚠️ Something went wrong. Try again.")

# -----------------------------
# BUILD BOT
# -----------------------------
app = ApplicationBuilder().token(TOKEN).build()

app.add_handler(CommandHandler("ask", ask_handler))
app.add_handler(CommandHandler("help", help_handler))
app.add_handler(CommandHandler("image", image_handler))  # ✅ NEW
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

print("🚀 Bot is running...\n")

app.run_polling()
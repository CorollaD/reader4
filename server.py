import os
import pickle
import json
from functools import lru_cache
from typing import Optional, List, Dict, Any
import httpx

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uuid
from datetime import datetime

from reader3 import Book, BookMetadata, ChapterContent, TOCEntry

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Where are the book folders located?
BOOKS_DIR = "."

# LLM Configuration - Default to DeepSeek
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_API_BASE = os.environ.get("LLM_API_BASE", "https://api.deepseek.com")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2000"))

# In-memory conversation storage (for simplicity, in production use a database)
conversations: Dict[str, List[Dict[str, Any]]] = {}

# Bookmarks storage
BOOKMARKS_FILE = "bookmarks.json"

# Pydantic Models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    book_id: str
    chapter_index: int
    include_context: bool = True
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    context_used: bool

# Bookmark Models
class BookmarkCreate(BaseModel):
    book_id: str
    chapter_index: int
    note: Optional[str] = None

class BookmarkResponse(BaseModel):
    id: str
    book_id: str
    chapter_index: int
    note: Optional[str]
    created_at: str
    chapter_title: Optional[str] = None
    book_title: Optional[str] = None

@lru_cache(maxsize=10)
def load_book_cached(folder_name: str) -> Optional[Book]:
    """
    Loads the book from the pickle file.
    Cached so we don't re-read the disk on every click.
    """
    file_path = os.path.join(BOOKS_DIR, folder_name, "book.pkl")
    if not os.path.exists(file_path):
        return None

    try:
        with open(file_path, "rb") as f:
            book = pickle.load(f)
        return book
    except Exception as e:
        print(f"Error loading book {folder_name}: {e}")
        return None

@app.get("/", response_class=HTMLResponse)
async def library_view(request: Request):
    """Lists all available processed books."""
    books = []

    # Scan directory for folders ending in '_data' that have a book.pkl
    if os.path.exists(BOOKS_DIR):
        for item in os.listdir(BOOKS_DIR):
            if item.endswith("_data") and os.path.isdir(item):
                # Try to load it to get the title
                book = load_book_cached(item)
                if book:
                    books.append({
                        "id": item,
                        "title": book.metadata.title,
                        "author": ", ".join(book.metadata.authors),
                        "chapters": len(book.spine)
                    })

    return templates.TemplateResponse("library.html", {"request": request, "books": books})

@app.get("/read/{book_id}", response_class=HTMLResponse)
async def redirect_to_first_chapter(book_id: str):
    """Helper to just go to chapter 0."""
    return await read_chapter(book_id=book_id, chapter_index=0)

@app.get("/read/{book_id}/{chapter_index}", response_class=HTMLResponse)
async def read_chapter(request: Request, book_id: str, chapter_index: int):
    """The main reader interface."""
    book = load_book_cached(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")

    if chapter_index < 0 or chapter_index >= len(book.spine):
        raise HTTPException(status_code=404, detail="Chapter not found")

    current_chapter = book.spine[chapter_index]

    # Calculate Prev/Next links
    prev_idx = chapter_index - 1 if chapter_index > 0 else None
    next_idx = chapter_index + 1 if chapter_index < len(book.spine) - 1 else None

    return templates.TemplateResponse("reader.html", {
        "request": request,
        "book": book,
        "current_chapter": current_chapter,
        "chapter_index": chapter_index,
        "book_id": book_id,
        "prev_idx": prev_idx,
        "next_idx": next_idx
    })

@app.get("/read/{book_id}/images/{image_name}")
async def serve_image(book_id: str, image_name: str):
    """
    Serves images specifically for a book.
    The HTML contains <img src="images/pic.jpg">.
    The browser resolves this to /read/{book_id}/images/pic.jpg.
    """
    # Security check: ensure book_id is clean
    safe_book_id = os.path.basename(book_id)
    safe_image_name = os.path.basename(image_name)

    img_path = os.path.join(BOOKS_DIR, safe_book_id, "images", safe_image_name)

    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(img_path)

# LLM Helper Functions
async def call_llm_api(messages: List[Dict[str, str]]) -> str:
    """Call LLM API with given messages."""
    if not LLM_API_KEY:
        return "Error: LLM API key not configured. Please set LLM_API_KEY environment variable."

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": LLM_MAX_TOKENS,
        "temperature": 0.7
    }

    # Debug logging
    print(f"\n=== LLM API Call Debug ===")
    print(f"API Base: {LLM_API_BASE}")
    print(f"Model: {LLM_MODEL}")
    print(f"API Key present: {'Yes' if LLM_API_KEY else 'No'}")
    print(f"API Key first 10 chars: {LLM_API_KEY[:10]}...")
    print(f"Messages count: {len(messages)}")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            print(f"Sending request to: {LLM_API_BASE}/chat/completions")
            response = await client.post(
                f"{LLM_API_BASE}/chat/completions",
                headers=headers,
                json=payload
            )
            print(f"Response status: {response.status_code}")

            response.raise_for_status()
            result = response.json()
            print(f"Response received successfully")
            return result["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        print(f"HTTP Status Error: {e.response.status_code}")
        print(f"Response text: {e.response.text[:500]}")
        return f"HTTP error {e.response.status_code}: {e.response.text[:200]}"
    except httpx.RequestError as e:
        print(f"Request Error type: {type(e).__name__}")
        print(f"Request Error args: {e.args}")
        print(f"Request Error: {repr(e)}")
        # 尝试获取更多详细信息
        error_details = []
        if hasattr(e, '__dict__'):
            for key, value in e.__dict__.items():
                error_details.append(f"{key}: {value}")
        if error_details:
            print(f"Error details: {error_details}")
        return f"Network error: {type(e).__name__}"
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {str(e)}")
        return f"Invalid response from API: JSON decode error"
    except KeyError as e:
        print(f"Key Error in response: {str(e)}")
        return f"Unexpected response format from API"
    except Exception as e:
        print(f"Unexpected Error: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error calling LLM API: {type(e).__name__}: {str(e)}"

def get_conversation_history(conversation_id: str) -> List[Dict[str, str]]:
    """Get conversation history for a given ID."""
    if conversation_id not in conversations:
        conversations[conversation_id] = []
    return conversations[conversation_id]

def add_to_conversation(conversation_id: str, role: str, content: str):
    """Add a message to conversation history."""
    if conversation_id not in conversations:
        conversations[conversation_id] = []
    conversations[conversation_id].append({"role": role, "content": content})

    # Keep only last 20 messages to avoid memory issues
    if len(conversations[conversation_id]) > 20:
        conversations[conversation_id] = conversations[conversation_id][-20:]

# Bookmark Management Functions
def load_bookmarks() -> List[Dict[str, Any]]:
    """Load bookmarks from JSON file."""
    if not os.path.exists(BOOKMARKS_FILE):
        return []

    try:
        with open(BOOKMARKS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading bookmarks: {e}")
        return []

def save_bookmarks(bookmarks: List[Dict[str, Any]]):
    """Save bookmarks to JSON file."""
    try:
        with open(BOOKMARKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(bookmarks, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving bookmarks: {e}")

def add_bookmark(bookmark: BookmarkCreate) -> str:
    """Add a new bookmark and return its ID."""
    bookmarks = load_bookmarks()
    bookmark_id = str(uuid.uuid4())

    new_bookmark = {
        "id": bookmark_id,
        "book_id": bookmark.book_id,
        "chapter_index": bookmark.chapter_index,
        "note": bookmark.note,
        "created_at": datetime.now().isoformat()
    }

    bookmarks.append(new_bookmark)
    save_bookmarks(bookmarks)
    return bookmark_id

def delete_bookmark(bookmark_id: str) -> bool:
    """Delete a bookmark by ID."""
    bookmarks = load_bookmarks()
    initial_length = len(bookmarks)

    bookmarks = [b for b in bookmarks if b["id"] != bookmark_id]

    if len(bookmarks) < initial_length:
        save_bookmarks(bookmarks)
        return True
    return False

def get_bookmarks() -> List[Dict[str, Any]]:
    """Get all bookmarks."""
    return load_bookmarks()

def get_bookmarks_for_book(book_id: str) -> List[Dict[str, Any]]:
    """Get bookmarks for a specific book."""
    bookmarks = load_bookmarks()
    return [b for b in bookmarks if b["book_id"] == book_id]

# LLM API Endpoints
@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_llm(request: ChatRequest):
    """Chat with LLM about the current book chapter."""
    # Load the book
    book = load_book_cached(request.book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")

    if request.chapter_index < 0 or request.chapter_index >= len(book.spine):
        raise HTTPException(status_code=404, detail="Chapter not found")

    # Generate conversation ID if not provided
    conversation_id = request.conversation_id or f"{request.book_id}_{request.chapter_index}"

    # Get conversation history
    history = get_conversation_history(conversation_id)

    # Prepare messages
    messages = []

    # Add system prompt with book context if requested
    if request.include_context:
        current_chapter = book.spine[request.chapter_index]
        context_text = current_chapter.text[:2000]  # Limit context length

        system_prompt = f"""你是一个专业的阅读助手，专门帮助用户理解和分析书籍内容。用户正在阅读书籍《{book.metadata.title}》，作者：{', '.join(book.metadata.authors)}。

当前章节内容（上下文）：
{context_text}

请根据以上上下文内容帮助用户：
1. 回答关于本章节内容的问题
2. 提供章节分析和解读
3. 讨论主题、人物、情节等
4. 如果问题超出上下文范围，请礼貌说明
5. 请用中文回答，除非用户特别要求使用其他语言

请基于提供的上下文内容，帮助用户理解和讨论这一章节。"""
        messages.append({"role": "system", "content": system_prompt})
    else:
        messages.append({"role": "system", "content": "你是一个专业的阅读助手，专门帮助用户理解和分析书籍内容。请用中文回答用户关于书籍的问题，除非用户特别要求使用其他语言。"})

    # Add conversation history
    messages.extend(history)

    # Add user's new message
    messages.append({"role": "user", "content": request.message})

    # Call LLM
    llm_response = await call_llm_api(messages)

    # Update conversation history
    add_to_conversation(conversation_id, "user", request.message)
    add_to_conversation(conversation_id, "assistant", llm_response)

    return ChatResponse(
        response=llm_response,
        conversation_id=conversation_id,
        context_used=request.include_context
    )

@app.get("/api/conversation/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get conversation history."""
    return JSONResponse(content=get_conversation_history(conversation_id))

@app.delete("/api/conversation/{conversation_id}")
async def clear_conversation(conversation_id: str):
    """Clear conversation history."""
    if conversation_id in conversations:
        conversations[conversation_id] = []
    return JSONResponse(content={"status": "cleared"})

# Bookmark API Endpoints
@app.post("/api/bookmarks", response_model=BookmarkResponse)
async def create_bookmark(bookmark: BookmarkCreate):
    """Create a new bookmark."""
    # Verify the book exists
    book = load_book_cached(bookmark.book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")

    # Verify chapter index is valid
    if bookmark.chapter_index < 0 or bookmark.chapter_index >= len(book.spine):
        raise HTTPException(status_code=400, detail="Invalid chapter index")

    # Add bookmark
    bookmark_id = add_bookmark(bookmark)

    # Get chapter title
    chapter_title = book.spine[bookmark.chapter_index].title

    return BookmarkResponse(
        id=bookmark_id,
        book_id=bookmark.book_id,
        chapter_index=bookmark.chapter_index,
        note=bookmark.note,
        created_at=datetime.now().isoformat(),
        chapter_title=chapter_title,
        book_title=book.metadata.title
    )

@app.get("/api/bookmarks", response_model=List[BookmarkResponse])
async def list_bookmarks():
    """Get all bookmarks with enriched information."""
    bookmarks = get_bookmarks()
    enriched_bookmarks = []

    for bookmark in bookmarks:
        # Load book to get titles
        book = load_book_cached(bookmark["book_id"])
        if book:
            chapter_title = None
            if bookmark["chapter_index"] < len(book.spine):
                chapter_title = book.spine[bookmark["chapter_index"]].title

            enriched_bookmarks.append(BookmarkResponse(
                id=bookmark["id"],
                book_id=bookmark["book_id"],
                chapter_index=bookmark["chapter_index"],
                note=bookmark.get("note"),
                created_at=bookmark["created_at"],
                chapter_title=chapter_title,
                book_title=book.metadata.title
            ))
        else:
            # Book might have been deleted, include basic info
            enriched_bookmarks.append(BookmarkResponse(
                id=bookmark["id"],
                book_id=bookmark["book_id"],
                chapter_index=bookmark["chapter_index"],
                note=bookmark.get("note"),
                created_at=bookmark["created_at"],
                chapter_title=None,
                book_title=None
            ))

    return enriched_bookmarks

@app.get("/api/bookmarks/{book_id}", response_model=List[BookmarkResponse])
async def list_bookmarks_for_book(book_id: str):
    """Get bookmarks for a specific book."""
    book = load_book_cached(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")

    bookmarks = get_bookmarks_for_book(book_id)
    enriched_bookmarks = []

    for bookmark in bookmarks:
        chapter_title = None
        if bookmark["chapter_index"] < len(book.spine):
            chapter_title = book.spine[bookmark["chapter_index"]].title

        enriched_bookmarks.append(BookmarkResponse(
            id=bookmark["id"],
            book_id=bookmark["book_id"],
            chapter_index=bookmark["chapter_index"],
            note=bookmark.get("note"),
            created_at=bookmark["created_at"],
            chapter_title=chapter_title,
            book_title=book.metadata.title
        ))

    return enriched_bookmarks

@app.delete("/api/bookmarks/{bookmark_id}")
async def remove_bookmark(bookmark_id: str):
    """Delete a bookmark."""
    success = delete_bookmark(bookmark_id)
    if not success:
        raise HTTPException(status_code=404, detail="Bookmark not found")
    return JSONResponse(content={"status": "deleted", "id": bookmark_id})

@app.get("/api/bookmarks/check/{book_id}/{chapter_index}")
async def check_bookmark_exists(book_id: str, chapter_index: int):
    """Check if a bookmark exists for the current position."""
    bookmarks = get_bookmarks_for_book(book_id)
    for bookmark in bookmarks:
        if bookmark["chapter_index"] == chapter_index:
            return JSONResponse(content={"exists": True, "id": bookmark["id"]})
    return JSONResponse(content={"exists": False})

if __name__ == "__main__":
    import uvicorn
    print("Starting server at http://127.0.0.1:8123")
    print(f"LLM Configuration: Model={LLM_MODEL}, Base={LLM_API_BASE}")
    if not LLM_API_KEY:
        print("WARNING: LLM_API_KEY not set. LLM chat functionality will not work.")
    uvicorn.run(app, host="127.0.0.1", port=8123)
